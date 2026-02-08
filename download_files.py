# run once

import os
import gzip
import shutil
import urllib.request

DATA_DIR = "data"
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

os.makedirs(DATA_DIR, exist_ok=True)

for file_name in FILES:
    file_path = os.path.join(DATA_DIR, file_name)
    decompressed_path = file_path.replace(".gz", "")
    urllib.request.urlretrieve(BASE_URL + file_name, file_path)
    with gzip.open(file_path, "rb") as f_in:
        with open(decompressed_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    os.remove(file_path)


# idx3 : 4 bytes
# number of images 4 bytes
# number of rows 4 bytes
# #number of columns 4 bytes
# pixel data: 1 byrte per pxiel 0-255
