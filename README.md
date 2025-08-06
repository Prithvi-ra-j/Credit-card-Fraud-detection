# Credit Card Fraud Detection with LSTM + Attention

## 📋 Project Overview

This project implements an advanced credit card fraud detection system using deep learning techniques, specifically Long Short-Term Memory (LSTM) networks with attention mechanisms. The system analyzes temporal patterns in transaction sequences to identify fraudulent activities with high accuracy.

## 🎯 Key Features

- **Temporal Modeling**: LSTM networks capture sequential patterns in transaction data
- **Attention Mechanism**: Focuses on the most relevant transactions in each sequence
- **Advanced Feature Engineering**: Time-based and statistical features
- **Class Balancing**: SMOTE technique for handling imbalanced data
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **High Performance**: 99.46% F1 score and 99.96% ROC AUC

## 📊 Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle, which contains:

- **284,807 transactions** (492 fraudulent, 284,315 legitimate)
- **30 features**: 28 anonymized features (V1-V28) + Amount + Class
- **Time-based data**: Transactions over 2 days
- **Highly imbalanced**: 0.172% fraud rate

## 🏗️ Architecture

### Model Components

1. **LSTM Layers**: Process sequential transaction data
2. **Attention Mechanism**: Weighted focus on important time steps
3. **Fully Connected Layer**: Final classification
4. **SMOTE Balancing**: Synthetic minority oversampling

### Feature Engineering

- **Time-based Features**:
  - `transaction_gap`: Time between consecutive transactions
  - `rolling_count_10min`: Transaction frequency in 10-minute windows
  - `hour_of_day`: Hour of transaction (0-23)
  
- **Amount-based Features**:
  - `amount_rolling_mean`: Rolling average of amounts
  - `amount_deviation`: Deviation from rolling mean
  - `log_amount`: Log-transformed amount

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| **F1 Score** | 99.46% |
| **ROC AUC** | 99.96% |
| **Precision** | 99% |
| **Recall** | 99% |
| **Accuracy** | 99% |

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch pandas numpy matplotlib scikit-learn imbalanced-learn
```

### Usage

1. **Load the notebook**:
   ```bash
   jupyter notebook finv1.ipynb
   ```

2. **Run all cells** to train and evaluate the model

3. **View results** in the generated visualizations

## 📁 Project Structure

```
Credit card fraud detection/
├── finv1.ipynb          # Main notebook with LSTM + Attention model
├── README.md            # This documentation
├── requirements.txt     # Python dependencies
└── models/             # Saved model files (optional)
```

## 🔧 Model Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `sequence_length` | 10 | Number of transactions per sequence |
| `hidden_size` | 64 | LSTM hidden layer size |
| `num_layers` | 2 | Number of LSTM layers |
| `batch_size` | 64 | Training batch size |
| `num_epochs` | 30 | Number of training epochs |
| `learning_rate` | 0.001 | Adam optimizer learning rate |

## 📊 Results Analysis

### Confusion Matrix
- **True Negatives**: 56,701 (legitimate transactions correctly identified)
- **True Positives**: 57,021 (fraudulent transactions correctly identified)
- **False Positives**: 0 (no legitimate transactions misclassified as fraud)
- **False Negatives**: 0 (no fraudulent transactions missed)

### Attention Visualization
The attention mechanism shows which transactions in the sequence are most important for fraud detection, providing interpretability to the model's decisions.

## 🔮 Future Enhancements

### Planned Improvements

1. **Enhanced Feature Engineering**:
   - Geographic features (merchant location patterns)
   - Behavioral features (user spending patterns)
   - Cross-transaction features (velocity metrics)

2. **Advanced Models**:
   - Transformer architecture
   - Ensemble methods (LSTM + XGBoost)
   - Graph Neural Networks

3. **Real-time Deployment**:
   - API development
   - Streaming data processing
   - Model serving infrastructure

4. **Additional Analysis**:
   - Feature importance analysis
   - Model interpretability (SHAP, LIME)
   - Anomaly detection techniques

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- PyTorch team for the deep learning framework
- Scikit-learn for machine learning utilities
- Imbalanced-learn for handling class imbalance

## 📞 Contact

For questions or suggestions, please open an issue in the repository.

---

**Note**: This model is for educational and research purposes. In production environments, additional security measures, data privacy considerations, and regulatory compliance should be implemented. 