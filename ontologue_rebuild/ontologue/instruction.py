import re
import torch
from torch import nn
from .data import GO
from .util import log


class GOInstructionDecoder(nn.Module):
    """Optional supervised sequence-to-GO comparator, independent of score fusion."""
    def __init__(self, encoder, vocabulary, config):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        revision=config['revision']
        if not re.fullmatch(r'[0-9a-f]{40}',revision):
            raise ValueError('Pin T5 revision to a full SHA')
        self.encoder=encoder.requires_grad_(False)
        self.encoder.eval()
        self.vocab=vocabulary
        self.tokenizer=AutoTokenizer.from_pretrained(config['checkpoint'],revision=revision)
        decoder=AutoModelForSeq2SeqLM.from_pretrained(config['checkpoint'],revision=revision)
        if config.get('lora',True):
            decoder=get_peft_model(decoder,LoraConfig(task_type='SEQ_2_SEQ_LM',r=8,lora_alpha=16,target_modules=['q','v']))
        self.decoder=decoder
        self.config=config
        self.adapter=nn.Linear(encoder.dimension,decoder.config.d_model*config['prefix_tokens'])
        log(f'[instruction] trainable={sum(p.numel() for p in self.parameters() if p.requires_grad):,}')

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def inputs(self, sequences, aspect):
        device=self.adapter.weight.device
        prompt=self.tokenizer([f'List Gene Ontology terms for {aspect.replace("_"," ")}:']*len(sequences),padding=True,return_tensors='pt').to(device)
        with torch.no_grad():
            protein=self.encoder(sequences)
        prefix=self.adapter(protein).reshape(len(sequences),self.config['prefix_tokens'],-1)
        text=self.decoder.get_input_embeddings()(prompt.input_ids)
        mask=torch.cat([torch.ones(prefix.shape[:2],dtype=prompt.attention_mask.dtype,device=device),prompt.attention_mask],1)
        return torch.cat([prefix,text],1),mask

    def forward(self, proteins, aspect):
        embeddings,mask=self.inputs([p.sequence for p in proteins],aspect)
        texts=[' '.join(sorted(t for t in p.labels if t in self.vocab.index and self.vocab.aspects[self.vocab.index[t]]==aspect)) for p in proteins]
        tokens=self.tokenizer(texts,padding=True,return_tensors='pt').input_ids.to(embeddings.device)
        if tokens.shape[1]>self.config['max_target_tokens']:
            raise ValueError('GO target exceeds configured length; no silent truncation')
        labels=tokens.masked_fill(tokens==self.tokenizer.pad_token_id,-100)
        return self.decoder(inputs_embeds=embeddings,attention_mask=mask,labels=labels).loss

    @torch.no_grad()
    def generate_terms(self, sequences, aspect):
        self.eval()
        embeddings,mask=self.inputs(sequences,aspect)
        hidden=self.decoder.get_encoder()(inputs_embeds=embeddings,attention_mask=mask,return_dict=True)
        tokens=self.decoder.generate(encoder_outputs=hidden,attention_mask=mask,max_new_tokens=self.config['max_target_tokens'],do_sample=False)
        texts=self.tokenizer.batch_decode(tokens,skip_special_tokens=True)
        allowed={t for t in self.vocab.terms if self.vocab.aspects[self.vocab.index[t]]==aspect}
        return [(set(GO.findall(text))&allowed,text) for text in texts]
