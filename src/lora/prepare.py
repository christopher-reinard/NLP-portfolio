from core.data import prepare
from core.model import download

if __name__ == '__main__':
    prepare()
    download()
    print('Data and model downloaded.')