"""Resolve current HF commit IDs; inspect data cards before using them."""
from huggingface_hub import HfApi


def main():
    api=HfApi()
    for env,kind,repo in [('GOGPT_REVISION','dataset','wanglab/gogpt-training-data'),
                          ('BIOREASON_REVISION','dataset','wanglab/bioreason-pro-test-data'),
                          ('ESM_REVISION','model','facebook/esm2_t12_35M_UR50D')]:
        info=api.dataset_info(repo) if kind=='dataset' else api.model_info(repo)
        print(f'export {env}={info.sha}')


if __name__=='__main__':
    main()
