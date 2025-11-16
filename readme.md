# Crack Detection - Inspection 4.0

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25-red?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Accuracy](https://img.shields.io/badge/Accuracy-95%25-brightgreen)]()

This project leverages **AI and deep learning** to automatically detect cracks in concrete and other structures, helping to prevent structural failures and reduce inspection costs. It combines a **pre-trained ResNet50 model** fine-tuned for crack detection with a **user-friendly Streamlit app** for interactive image analysis.

## Key Features

- **Automated Crack Detection**: Classifies images as `Positive` (crack) or `Negative` (no crack).  
- **Grad-CAM Visualization**: Highlights areas in the image most likely to contain cracks.  
- **Fast and Accurate**: Uses 5,000 cracked and 5,000 non-cracked images for rapid training, achieving ~95% accuracy and high recall.  
- **Interactive Web Interface**: Upload your images via the Streamlit app and instantly get predictions and heatmaps.

## Business Value

- **Reduce Inspection Costs**: Automates visual inspection, reducing manual effort.  
- **Prevent Structural Failures**: Detects cracks early to enable timely maintenance.  
- **Easy Deployment**: Streamlit app allows engineers and inspectors to use the model without coding.  

## How to Use

1. Clone the repository:  
```bash
git clone <your-repo-url>
cd crack-detection
```

2. Clone the dataset from Hugging Face into `data/data_small`
```bash
git lfs install
git clone https://huggingface.co/datasets/nasserCha/crack-detection data/data_small
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Launch the Streamlit app:
```bash
streamlit run app/app.py
```

5. Upload a JPG or PNG image of a structure and see the prediction probability, crack classification, and Grad-CAM visualization.

## Model

- **Base Architecture**: ResNet50 pre-trained on ImageNet.  
- **Fine-Tuning**: Last 30 layers fine-tuned for crack detection.  
- **Threshold**: 0.2 selected to maximize recall while maintaining high accuracy.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

© 2025 - Crack Detection Project | Nasser Chaouchi  
**Nasser Chaouchi – Data Scientist**