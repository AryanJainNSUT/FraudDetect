# 🛡️ FraudDetect — Credit Card Fraud Detection

Hey there! 👋 Welcome to **FraudDetect**, a machine learning project I built to catch credit card fraud. 

Instead of just grabbing a standard dataset from Kaggle and throwing a model at it, I wanted to build something that actually feels like a real-world application. So I built this full-stack system: a Python ML pipeline for the heavy lifting and a Node.js/Express web app for the interface.

---

## 🖼️ What does it do?

FraudDetect trains four different machine learning models on a realistic dataset and lets you play around with the predictions through a clean web dashboard. You can type in custom transaction details or just use the pre-built test cases to see what happens. 

When you hit predict, you get:
- **Fraud / Genuine verdict**
- **Risk probability (0–100%)**
- **Confidence rating (High / Medium / Low)**
- **A plain-English explanation** telling you *why* the model thinks it's fraud (e.g., "The transaction is 70x their normal spend").

If you're curious about the math, check out the **Model Insights** tab. It has all the evaluation charts (ROC curve, PR curve, confusion matrices, etc.) and a table comparing how the different models performed.

---

## 📁 How is the code organized?

Here's a quick map of the repo:

```
.
├── generate_data.py       # Generates our 60k synthetic transaction dataset
├── train.py               # The ML pipeline: EDA → training → tuning → plots
├── predict.py             # Called by the Express server to make live predictions
├── utils.py               # Shared scaler logic (to avoid data leakage)
├── server.js              # Express server holding it all together
├── package.json           # Node.js dependencies
├── requirements.txt       # Python dependencies
├── .gitignore
├── README.md              # You are here!
└── public/                # All the frontend stuff (HTML, CSS, JS, and plots)
```

---

## 🧠 The Machine Learning Part

### The Dataset
I wrote a custom script (`generate_data.py`) to generate 60,000 synthetic transactions (about 1.2% are fraud). 

**Why didn't I just use a Kaggle dataset?** The famous ULB dataset uses PCA-anonymized features (V1–V28) for privacy. That's great for privacy, but terrible for building a UI you can actually interact with. By generating my own data, I could use features that actually make sense to a human:

| Feature | What it means |
|---|---|
| `transaction_amount` | The value of the transaction in Rupees (₹) |
| `distance_from_home` | Miles between the transaction and the cardholder's home |
| `time_since_last_trans` | Minutes since their previous transaction |
| `declined_last_24h` | How many times their card was declined recently (huge red flag!) |
| `avg_amount_ratio` | This amount ÷ their historical average |
| `online_transaction` | 1 = online, 0 = in-person store |
| `foreign_transaction` | 1 = abroad, 0 = domestic |

I also deliberately added **3% random noise** to the labels. In the real world, fraud data is messy. Adding noise ensures the models can't cheat their way to 100% accuracy.

### Dealing with Imbalance
Since fraud is rare (1.2%), a lazy model could just guess "Genuine" every time and be 98.8% accurate. To fix this, I compared two techniques:
1. **Class Weights**: Telling the model to care a lot more when it gets a fraud case wrong.
2. **SMOTE**: Generating fake "synthetic" fraud cases to balance the scales before training.

### Evaluating the Models
I trained Logistic Regression, Decision Trees, Random Forests, and XGBoost. Instead of looking at accuracy, I optimized for **PR-AUC** (Precision-Recall Area Under Curve), which is much better for imbalanced data. I also tuned the best model (XGBoost) using `RandomizedSearchCV`.

---

## 🚀 Want to run it yourself?

It's super easy to get running locally. You just need Python 3.10+ and Node.js 18+.

**1. Install Python packages**
```bash
pip install -r requirements.txt
```

**2. Generate the data**
```bash
python generate_data.py
```

**3. Train the models** (Takes a few minutes)
```bash
python train.py
```
*(This spits out the trained `model.pkl`, the `scaler.pkl`, and draws all the plots).*

**4. Install Node dependencies & start the server**
```bash
npm install
node server.js
```
Then just open **http://localhost:3000** in your browser!

---

## 🧪 Try these test cases

Once the app is running, try clicking the preset buttons:

| Scenario | What should happen |
|---|---|
| ☕ Normal Coffee Shop | **Genuine** (~1% risk) |
| ✈️ Impossible Travel | **Fraud** (~90% risk) |
| 🔄 Card Testing | **Fraud** (~85% risk) |
| 💸 High-Value Drain (₹3,500) | **Fraud** (~95% risk) |

---

## 📈 Expected Results

If you run the training script, your final tuned model should hit roughly these numbers on the test set:

- **Precision**: ~0.78 – 0.86
- **Recall**: ~0.82 – 0.91
- **F1 Score**: ~0.80 – 0.88
- **ROC-AUC**: ~0.97 – 0.99
- **PR-AUC**: ~0.78 – 0.88

*(Again, these aren't 100% perfect because of the intentional noise I added to make it realistic!)*

---

## 🔮 What's Next?
If I keep working on this, I'd probably want to:
- Use **Kafka** to stream transactions in real-time instead of hitting an API.
- Add some authentication so random people can't hit the API.

---

### License
MIT - feel free to use this for your own learning!
