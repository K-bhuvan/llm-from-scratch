# Acknowledgments and Data Citations

This project uses open-source libraries and public datasets. Thanks to their maintainers and contributors.

## Datasets

The default training/data-prep pipeline references the following datasets:

1. TinyStories
- Hugging Face: https://huggingface.co/datasets/roneneldan/TinyStories
- Used by: pretraining data preparation (`prepare_tinystories.py`)

2. Databricks Dolly 15k
- Hugging Face: https://huggingface.co/datasets/databricks/databricks-dolly-15k
- Used by: instruction SFT data preparation (`prepare_instruction_data.py` default)

3. Anthropic HH-RLHF
- Hugging Face: https://huggingface.co/datasets/Anthropic/hh-rlhf
- Used by: preference/DPO data preparation (`prepare_preference_data.py` default)

Before using these datasets, verify license and acceptable-use terms on each dataset card.

## Core Libraries

- PyTorch: https://pytorch.org/
- Hugging Face Datasets: https://github.com/huggingface/datasets
- Hugging Face Tokenizers: https://github.com/huggingface/tokenizers
- TensorBoard: https://github.com/tensorflow/tensorboard
- Matplotlib: https://matplotlib.org/

## DPO Method Reference

The preference optimization stage follows the DPO objective style introduced in:

Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., and Finn, C. (2023).
Direct Preference Optimization: Your Language Model is Secretly a Reward Model.
https://arxiv.org/abs/2305.18290
