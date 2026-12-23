from pathlib import Path
from urllib.request import urlopen

import hashlib


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/Telco-Customer-Churn.csv"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

EXPECTED_SHA256 = (
    "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
)


def download_dataset():

    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if DATA_PATH.exists():

        content = DATA_PATH.read_bytes()

    else:

        print("Downloading IBM Telco dataset...")

        with urlopen(DATA_URL, timeout=60) as response:

            content = response.read()

    checksum = hashlib.sha256(
        content
    ).hexdigest()

    if checksum != EXPECTED_SHA256:

        raise ValueError(
            "Dataset checksum verification failed."
        )

    if not DATA_PATH.exists():

        DATA_PATH.write_bytes(content)

    print("Dataset ready:", DATA_PATH)

    print("SHA-256 verification passed.")


if __name__ == "__main__":

    download_dataset()