from sklearn.model_selection import train_test_split
import pandas as pd
import os

def main():
    here = os.path.dirname(__file__)
    labels_csv = os.path.join(here, 'labels', 'labels.csv')
    out_train = os.path.join(here, 'labels', 'train.csv')
    out_val = os.path.join(here, 'labels', 'val.csv')

    df = pd.read_csv(labels_csv)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df['breed']
    )

    train_df.to_csv(out_train, index=False)
    val_df.to_csv(out_val, index=False)
    print(f"Saved {len(train_df)} rows -> {out_train}")
    print(f"Saved {len(val_df)} rows -> {out_val}")


if __name__ == '__main__':
    main()
