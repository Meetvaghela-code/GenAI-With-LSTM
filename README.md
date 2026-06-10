## **Generative AI with LSTM - Text Generation** 

## **Overview** 

This project implements a text generation system using an LSTM (Long Short-Term Memory) neural network. The model is trained on Shakespeare's text and learns to predict the next word in a sequence. After training, the model can generate new text based on a given seed input. 

## **Dataset** 

The dataset used for this project is Shakespeare's text dataset. 

Dataset Format: 

- Text file (.txt) • Contains a large collection of Shakespeare's writings 

Before training, the text is cleaned and converted into a format suitable for the LSTM model. 

## **Project Workflow** 

## **1. Data Preprocessing** 

The following preprocessing steps were performed: 

- Loaded the text dataset 

- Converted all text to lowercase 

- Removed punctuation and special characters 

- Tokenized the text into words 

- Created input-output sequences for next-word prediction 

- Applied padding to make all sequences the same length 

Example: 

Input Sequence: 

to be or not to 

Output Word: 

be 

1 

## **2. Tokenization** 

Keras Tokenizer was used to convert words into numerical IDs. 

Example: 

the -> 1 

king -> 25 

love -> 102 

These numerical values are used as input to the model. 

## **3. Model Architecture** 

The model consists of: 

- Embedding Layer 

- LSTM Layer 

- Dropout Layer 

- LSTM Layer 

- Dense Output Layer with Softmax Activation 

Architecture: 

Embedding(100) 

↓ 

LSTM(150) 

↓ 

Dropout(0.2) 

↓ 

LSTM(100) 

↓ 

Dense(Vocabulary Size, Softmax) 

2 

## **Model Summary** 

Total Parameters: ~6.3 Million 

The model predicts the probability of the next word from the vocabulary. 

## **Training** 

Dataset Split: 

- Training Data: 80% 

- Validation Data: 20% 

Training Configuration: 

- Optimizer: Adam 

- Loss Function: Sparse Categorical Crossentropy 

- Batch Size: 128 

- Epochs: 5 

- Early Stopping Used: Yes 

## **Why Sparse Categorical Crossentropy?** 

Initially, one-hot encoding caused very high memory usage because of the large vocabulary size. 

To solve this issue: 

- Labels were kept as integer values 

- Sparse Categorical Crossentropy was used 

This reduced memory consumption significantly and allowed efficient training. 

## **Text Generation** 

After training, the model generates text by: 

1. Taking a seed text as input 

2. Predicting the next word 

3. Appending the predicted word to the sequence 

4. Repeating the process multiple times 

Example Seed Text: 

3 

the king 

Generated Text: 

the king shall be ... 

(The output will vary depending on training.) 

## **Technologies Used** 

- Python 

- TensorFlow / Keras 

- NumPy 

- Scikit-Learn 

## **Project Structure** 

text_generation_lstm/ 

├── shakespeare.txt 

├── train.py 

├── model.h5 

├── requirements.txt 

└── README.md 

## **Results** 

Seed: the king

Generated:
the king raiment to spite on his sweet palace and better and now thou art i say you my allhallowmas but he

Seed: to be

Generated:
to be the change of my region desires where like his report and make my sweet wind from all another timelyparted oerborne

Seed: love is

Generated:
love is pompeys blessed that i have forth him and be so outweighs as drawn wise fair to still did we accidence

# Comparison: 5 Epochs vs 10 Epochs

## Training Performance

| Metric              | 5 Epochs | 10 Epochs (Stopped at 8) |
| ------------------- | -------- | ------------------------ |
| Training Accuracy   | 9.6%     | 11.2%                    |
| Validation Accuracy | 8.7%     | 9.3%                     |
| Training Loss       | 5.91     | 5.57                     |
| Validation Loss     | 6.43     | 6.52                     |

## Generated Text Quality

### After 5 Epochs

Seed: "the king"

Generated:

the king of the world and the king of the world and the world and the world and the slovenly tradesmen receivest

Observation:

* Repetitive text generation
* Frequent looping of words and phrases
* Limited vocabulary diversity

### After 10 Epochs

Seed: "the king"

Generated:

the king raiment to spite on his sweet palace and better and now thou art i say you my allhallowmas but he

Observation:

* More diverse vocabulary
* Better sentence variation
* Reduced repetition
* More Shakespeare-like words appeared in the output

## Analysis

Training the model for additional epochs improved its ability to learn language patterns from the dataset. The generated text became more diverse and less repetitive compared to the 5-epoch model.

Although the validation loss increased slightly after several epochs, the generated text quality improved and showed a richer vocabulary. This indicates that the model learned more contextual information from the training data.

## Conclusion

The model trained for more epochs produced better text generation results than the 5-epoch model. The generated sentences contained a wider range of words and demonstrated improved language modeling capabilities, making the later model more suitable for text generation tasks.


The model successfully: 

- Learned word patterns from Shakespeare's text 

- Predicted the next word in a sequence 

- Generated new text from a given seed input 

The quality of generated text improves with additional training epochs and larger datasets. 

 

