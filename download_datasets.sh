#!/bin/bash
# 下载开源数据集脚本

set -e

DATASETS_DIR="data/raw"
mkdir -p "$DATASETS_DIR"

echo "=========================================="
echo "  CyberShield 开源数据集下载工具"
echo "=========================================="

if [ "$1" = "cicids" ]; then
    echo -e "\n[CICIDS2017] 请手动下载:"
    echo "URL: https://www.unb.ca/cic/datasets/ids-2017.html"
    echo "解压到: $DATASETS_DIR/"
    echo ""
    echo "或使用kaggle API:"
    echo "  pip install kaggle"
    echo "  kaggle datasets download -d chetankaggle/ids2017 -p $DATASETS_DIR"
    echo "  unzip $DATASETS_DIR/ids2017.zip -d $DATASETS_DIR"

elif [ "$1" = "unsw" ]; then
    echo -e "\n[UNSW-NB15] 请手动下载:"
    echo "URL: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/"
    echo "下载 UNSW_NB15_training-set.csv 到项目根目录"
    echo ""
    echo "或使用wget:"
    echo "  wget https://www.unsw.adfa.edu.au/webley/datasets/UNSW-NB15/UNSW_NB15_training-set.csv"

elif [ "$1" = "cicids2018" ]; then
    echo -e "\n[CICIDS2018] 请手动下载:"
    echo "URL: https://www.unb.ca/cic/datasets/ids-2018.html"
    echo "解压到: $DATASETS_DIR/"

else
    echo -e "\nUsage: $0 {cicids|unsw|cicids2018}"
    echo ""
    echo "支持的开源数据集:"
    echo "  cicids    - CICIDS 2017 (推荐，代码已适配)"
    echo "  cicids2018- CICIDS 2018"
    echo "  unsw      - UNSW-NB15"
fi

echo ""
echo "=========================================="
echo "  数据集下载指南"
echo "=========================================="
