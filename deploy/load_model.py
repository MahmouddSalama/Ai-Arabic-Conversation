import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Embedding, Bidirectional, Concatenate
import joblib 
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pydub import AudioSegment
from gtts import gTTS
import torch
import torchaudio
from transformers import pipeline
import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


porter_stemmer = PorterStemmer()
vocab_size=8304
max_seq_length=66
tokenizer=joblib.load("tokenizer")
vectorizer=joblib.load('vectorizer')
text_preprocessor = joblib.load(r'deploy\text_preprocessor')
question_list=pd.read_csv("data\saudi_qa.csv")['Question'].tolist()


def load_model():
    encoder_input = Input(shape=(None,))
    decoder_input = Input(shape=(None,))

    encoder_embedding = Embedding(vocab_size, 256)(encoder_input)
    encoder_gru1 = Bidirectional(GRU(256, return_sequences=True, return_state=True, dropout=0.2))
    encoder_outputs, forward_h1, backward_h1 = encoder_gru1(encoder_embedding)
    encoder_state = Concatenate()([forward_h1, backward_h1])

    encoder_gru2 = Bidirectional(GRU(256, return_sequences=True, return_state=True, dropout=0.2))
    encoder_outputs, forward_h2, backward_h2 = encoder_gru2(encoder_outputs)
    encoder_state = Concatenate()([forward_h2, backward_h2])

    decoder_embedding = Embedding(vocab_size, 256)(decoder_input)
    decoder_gru1 = GRU(512, return_sequences=True, return_state=True, dropout=0.2)
    decoder_output, _ = decoder_gru1(decoder_embedding, initial_state=encoder_state)

    decoder_gru2 = GRU(512, return_sequences=True, return_state=True, dropout=0.2)
    decoder_output, _ = decoder_gru2(decoder_output, initial_state=encoder_state)

    decoder_dense = Dense(vocab_size, activation='softmax')
    output = decoder_dense(decoder_output)

    model = Model([encoder_input, decoder_input], output)

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    model.load_weights("model.h5")
    
    return model

model=load_model()

def chatbot_response2(text):
    l=text[1]
    input_seq = tokenizer.texts_to_sequences([text[0]])
    padded_input_seq = tf.keras.preprocessing.sequence.pad_sequences(input_seq, maxlen=max_seq_length, padding='post')
    response_seq = model.predict([padded_input_seq, padded_input_seq])
    answer = np.argmax(response_seq, axis=-1)
   
    response_text = [tokenizer.sequences_to_texts(answer)[0],l]
    response_text = processing_output(response_text)
    return response_text


question_vectors = joblib.load("question_vectors")

def stem(input_string):
    words = word_tokenize(input_string)
    stemmed_string = ' '.join([porter_stemmer.stem(word) for word in words])
    return stemmed_string
def processing_output(txt):
    return text_preprocessor[txt[1]]
def chatbot_response(user_question, similarity_threshold=0.3):
    
    if ('سلام عليكم' in user_question) or ('مرحبا' in user_question):
        return "وعليكم السلام ورحمة الله وبركاته، أنا بوت للرد على أسئلتكم حول دولة السعودية."
    user_question = replace_heh_with_teh(user_question)
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, question_vectors).flatten()
    print(similarities)
    
    best_match_index = np.argmax(similarities)
    best_match_score = similarities[best_match_index]
    best_match_question = [question_list[best_match_index],best_match_index]

    if best_match_score > similarity_threshold:        
        return chatbot_response2(best_match_question)
    else:
        return "عذراً، لم أفهم سؤالك. حاول إعادة صياغته من فضلك."
    
    
def replace_heh_with_teh(text):
    pattern = re.compile(r'ه')

    replaced_text = re.sub(pattern, 'ة', text)

    return replaced_text