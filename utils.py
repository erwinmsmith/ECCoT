import re

from torch.utils.data import Dataset

# Auxiliary functions
def calc_weight(
        epoch: int,
        n_epochs: int,
        cutoff_ratio: float = 0.,
        warmup_ratio: float = 1 / 3,
        min_weight: float = 0.,
        max_weight: float = 1e-5
) -> float:
    """Calculates weights.
    Args:
        epoch: current epoch.
        n_epochs: the total number of epochs to train the model.
        cutoff_ratio: ratio of cutoff epochs (set weight to zero) and
            n_epochs.
        warmup_ratio: ratio of warmup epochs and n_epochs.
        min_weight: minimum weight.
        max_weight: maximum weight.
    Returns:
        The current weight of the KL term.
    """

    fully_warmup_epoch = n_epochs * warmup_ratio

    if epoch < n_epochs * cutoff_ratio:
        return 0.
    if warmup_ratio:
        return max(min(1., epoch / fully_warmup_epoch) * max_weight, min_weight)
    else:
        return max_weight


# Custom Dataset class
class MRFDataset(Dataset):
    def __init__(self, features, batch_indices):
        self.features = features
        self.batch_indices = batch_indices

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = self.features[idx]
        batch_index = self.batch_indices[idx]
        return feature, batch_index

# Function to split dataset into train and validation sets
def split_dataset(df, train_ratio=0.8):
    df = df.sample(frac=1).reset_index(drop=True)
    train_size = int(train_ratio * len(df))
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:]
    return train_df, val_df

# 文本清理函数
def clean_text(text):
    # 移除标点符号和数字
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    # 转换为小写
    text = text.lower()
    return text
    
def tokenize(text):
    return re.findall(r"(?u)\b\w\w+\b", clean_text(text))


def read_json_file(file_path):
    """The legacy readers also keep answers out of the text field."""
    from reqa import read_split
    return read_split(file_path, "test")


read_txt_files = read_json_file
read_txt_files2 = read_json_file
