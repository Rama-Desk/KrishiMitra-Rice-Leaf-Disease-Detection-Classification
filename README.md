# KrishiMitra — GitHub + Streamlit Deployment

KrishiMitra is the Streamlit deployment of the FedRice-XAI rice leaf disease research prototype. It recreates the previous green-and-white homepage concept and adds image upload, 10-class MobileNetV3-Small inference, confidence/probability display, predictive entropy and Grad-CAM.

## 1. Project structure

```text
KrishiMitra/
├── app.py
├── requirements.txt
├── packages.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── models/
    └── centralized_dataset2_best.pth  # add your trained checkpoint
```

## 2. Required model checkpoint

The included checkpoint is your uploaded **10-class centralized Dataset 2 checkpoint**. Its architecture and 10-output classifier were verified against MobileNetV3-Small. If you later update the model, use the checkpoint from your Kaggle output:

`/kaggle/working/FedRice-XAI/centralized_dataset2_best.pth`

Place it in this repository as:

`models/centralized_dataset2_best.pth`

The expected model is MobileNetV3-Small with the same ten-class ordering defined in `app.py`. Do not substitute the binary Healthy/Diseased model, Dataset 1 checkpoint, or a federated client checkpoint.

The verified 10-class checkpoint is included in this ZIP at `models/centralized_dataset2_best.pth`.

## 3. Create GitHub repository

1. Sign in to GitHub and choose **New repository**.
2. Repository name: `KrishiMitra`
3. Choose Public or Private. For Streamlit Community Cloud, the repository must be accessible to the connected GitHub account.
4. Create the repository.
5. Extract this project ZIP on your computer.
6. Copy the model checkpoint into `models/`.
7. Open a terminal in the extracted project directory and run:

```bash
git init
git add .
git commit -m "Initial KrishiMitra Streamlit application"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/KrishiMitra.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

If Git reports that `origin` already exists, use:

```bash
git remote set-url origin https://github.com/YOUR_USERNAME/KrishiMitra.git
git push -u origin main
```

### Model file and GitHub size

The recorded checkpoint was about 6 MB, so it is below GitHub's ordinary 100 MB per-file limit. Do not commit private farmer images, API keys, credentials, or personal data. For a larger future checkpoint, use Git LFS or external object storage and configure a secure download method.

## 4. Deploy on Streamlit Community Cloud

1. Visit https://share.streamlit.io/ or https://streamlit.io/cloud.
2. Sign in using GitHub.
3. Select **Create app**.
4. Select repository `YOUR_USERNAME/KrishiMitra`.
5. Branch: `main`.
6. Main file path: `app.py`.
7. Select **Deploy**.

Streamlit installs packages from `requirements.txt`. The app then loads the checkpoint from `models/centralized_dataset2_best.pth`.

## 5. Local test before deployment

Recommended: Python 3.10 or 3.11.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and start:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## 6. Research model configuration

- Architecture: MobileNetV3-Small
- Input: RGB 224 × 224
- Output classes: 10
- Normalization: ImageNet mean [0.485, 0.456, 0.406], standard deviation [0.229, 0.224, 0.225]
- Inference: PyTorch
- Explainability: Grad-CAM
- Reliability display: softmax confidence and normalized predictive entropy

Class order:
1. bacterial_leaf_blight
2. bacterial_leaf_streak
3. bacterial_panicle_blight
4. blast
5. brown_spot
6. dead_heart
7. downy_mildew
8. hispa
9. normal
10. tungro

## 7. Important deployment limits

This Streamlit app deploys the centralized 10-class inference model. It does not automatically run live federated learning. The FedAvg, FedProx and personalized-FL experiments remain research outputs until a separate Flower server/client system, authentication, client orchestration, secure update transport and monitoring are built and tested.

A Streamlit Community Cloud instance may have limited RAM/CPU and may not provide a GPU. Test model loading and prediction latency on the deployed instance. If CPU memory or startup limits are exceeded, use a suitable hosted inference service or a server with adequate resources.

Grad-CAM is generated on demand and may be slower on CPU.

## 8. Responsible use

- This is a research prototype, not a certified plant disease diagnostic service.
- Validate predictions with field observations and agricultural experts.
- Do not recommend pesticides or treatments solely from model output.
- Obtain consent before collecting or retaining farmer-uploaded images.
- Do not commit confidential data or secrets to GitHub.
- Confirm the app's behavior with varied field images, devices, lighting and rice varieties before public use.
