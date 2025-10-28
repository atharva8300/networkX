import string
import nltk
import numpy as np
import math
import networkx as nx
import matplotlib.pyplot as plt
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from numpy.linalg import norm

f = open("input2.txt",'r')
f.seek(0)
my_list = f.read().split("\n")
def remove_punctuation(test_list):
    new_list =[]
    for x in test_list:
        new_sentence = x.translate(str.maketrans('', '', string.punctuation))
        new_list.append(new_sentence)
    return new_list

def lower_case(test_list):
    new_list = []
    for x in test_list:
        new_list.append(x.lower())
    return new_list

def to_tokens(test_list):
    new_list = []
    for x in test_list:
        new_list.append(word_tokenize(x))
    # print("after tokenization")
    # print(new_list)
    return new_list

def remove_stopwords(test_list):
    english_stopwords = set(stopwords.words('english'))
    new_list =[]
    for x in test_list:
        filtered_words = [i for i in x if i not in english_stopwords]
        new_list.append(filtered_words)
    # print("\nafter removing stopwords")
    # print(new_list)
    return new_list

def lemontize(test_list):
    lemmatizer = WordNetLemmatizer()
    final_list = []
    for x in test_list:
        new_sentence = ""
        for y in x:
            new_sentence = new_sentence+lemmatizer.lemmatize(y)+" "
        final_list.append(new_sentence)
    # print("\nafter lemmatization")
    # print(final_list)
    return final_list

def remove_last_space(test_list):
    new_list = []
    for x in test_list:
        y = x[:-1]
        new_list.append(y)
    return new_list

def preprocess(test_list):
    test_list = remove_punctuation(test_list)
    test_list = lower_case(test_list)
    test_list = to_tokens(test_list)
    test_list = remove_stopwords(test_list)
    test_list = lemontize(test_list)
    test_list = remove_last_space(test_list)
    return test_list

my_list = preprocess(my_list)
# print("final preprocessed list of sentences")
# print(my_list)

##################### task 2 #########################
word_list = []
for x in my_list:
    for y in x.split():
        word_list.append(y)

word_list = list(set(word_list))
rows = len(word_list)
columns = len(my_list)
tf_idf_vector = np.zeros((rows,columns))

def sen_with_word(word):
    count = 0
    for x in my_list:
        if word in x:
            count+=1
#     print(f"{word} appears in {count} sentences")
    return count

def calculate_tf_idf(x,y):
    word = word_list[x]
    sentence = my_list[y]
    tf = sentence.count(word)
#     print(f"tf of {word} = {tf}")
    idf = math.log2(columns/sen_with_word(word))
#     print(f"idf of {word} = {idf}")
#     if tf*idf > 1:
#         print(x,y)
    return tf*idf

for x in range(rows):
    for y in range(columns):
        tf_idf_vector[x,y] = calculate_tf_idf(x,y)

# print(tf_idf_vector)

import random
def random_k_sentences(k):
    l = [x for x in range(columns)]
    sampled_elements = random.sample(l, k)
    inital_centroids = initialize_centroids(sampled_elements)
    return inital_centroids

def initialize_centroids(sampled_elements):
    centroids = []
    for x in sampled_elements:
        centroids.append(tf_idf_vector[:,x])
    return centroids

def calculate_max_similar_centroid(s,centroids):
    list_of_similarities = []
    for x in centroids:
        cos = np.dot(x,tf_idf_vector[:,s])/(norm(tf_idf_vector[:,s])*norm(x))
        list_of_similarities.append(cos)
    return list_of_similarities.index(max(list_of_similarities))

def initial_clusters(initial_centroids,k):
    clusters = []
    for i in range(k):
        clusters.append([])
    for s in range(columns):
        m = calculate_max_similar_centroid(s,initial_centroids)
        clusters[m].append(s)
    return clusters

def calc_mean_vector(x,k):
    sum_vec = np.zeros(rows)
    for i in x:
        sum_vec = sum_vec+tf_idf_vector[:,i]
    return (sum_vec/len(x))

def centroidal_func(prev_cluster,k):
    centroids = []
    for x in prev_cluster:
        centroids.append(calc_mean_vector(x,k))
    return centroids

def clusterization(centroids,k):
    clusters = []
    for i in range(k):
        clusters.append([])
    for s in range(columns):
        m = calculate_max_similar_centroid(s,centroids)
        clusters[m].append(s)
    return clusters

def k_means():
    # number of centroids = k
    k = int(input("enter k"))
    
    # initial_centroids are random k sentences
    initial_centroids = random_k_sentences(k)
    
    # assign_inital_clusters
    clusters = initial_clusters(initial_centroids,k)
    print(clusters)
    prev_cluster = clusters
    
    # repeat till cluster_prev != cluster_curr
    while(True):
        #calculate mean and new_centroids
        centroids = centroidal_func(prev_cluster,k)
        
        
        # assign_new_clusters
        new_cluster = clusterization(centroids,k)
        
        
        #check if cluster members are same
        if (new_cluster == prev_cluster) :
            return new_cluster,centroids
        prev_cluster = new_cluster

f,g = k_means()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

import random
from nltk.util import bigrams

# Assuming you have already defined 'f' which stores the clusters and 'my_list' which contains the original sentences.

# Step 1: Iterate through each cluster
for cluster_index, cluster in enumerate(f):
    # a. Find S1 (sentence closest to cluster centroid)
    cluster_centroid = g[cluster_index]  # The centroid of the current cluster

    max_similarity = -1
    closest_sentence_index = None

    for sentence_index in cluster:
        similarity = cosine_similarity(tf_idf_vector[:, sentence_index], cluster_centroid)

        if similarity > max_similarity:
            max_similarity = similarity
            closest_sentence_index = sentence_index

    S1 = my_list[closest_sentence_index]

    # b. Find S2 (sentence with at least 3 bigrams in common with S1)
    S2 = None
    S1_bigrams = set(bigrams(S1.split()))
    for sentence_index in cluster:
        sentence_bigrams = set(bigrams(my_list[sentence_index].split()))
        common_bigrams = S1_bigrams & sentence_bigrams
        if len(common_bigrams) >= 3:
            S2 = my_list[sentence_index]
            break

    # c. If S2 exists, continue with step d. Otherwise, save S1 and move to the next cluster.
    if S2 is None:
        continue

    # d. Construct a sentence graph G
    G = nx.DiGraph()

    # i. Add dummy start and end nodes
    G.add_node('start')
    G.add_node('end')

    # ii. Obtain the bigrams for S1 and S2
    S1_bigrams = list(bigrams(S1.split()))
    S2_bigrams = list(bigrams(S2.split()))

    # iii. Add nodes and edges for S1
    for i, bigram in enumerate(S1_bigrams):
        G.add_node(bigram)
        if i == 0:
            G.add_edge('start', bigram)
        if i == len(S1_bigrams) - 1:
            G.add_edge(bigram, 'end')
        else:
            G.add_edge(S1_bigrams[i - 1], bigram)

    # iv. Add nodes and edges for S2
    # ...

    # iv. Add nodes and edges for S2
    for i, bigram in enumerate(S2_bigrams):
        G.add_node(bigram)
        if i == 0:
            G.add_edge('start', bigram)
        if i == len(S2_bigrams) - 1:
            G.add_edge(bigram, 'end')
        else:
            G.add_edge(S2_bigrams[i - 1], bigram)

    # Step 2: Generate a sentence by traversing a path that covers all bigrams from 'start' to 'end'
    sentence = ['start']
    current_node = 'start'
    remaining_bigrams = list(S1_bigrams) + list(S2_bigrams)

    while current_node != 'end':
        next_bigrams = list(G.neighbors(current_node))
        available_bigrams = [bigram for bigram in next_bigrams if bigram in remaining_bigrams]

        if not available_bigrams:
            break

        next_b = random.choice(available_bigrams)
        sentence.extend(next_b)
        remaining_bigrams.remove(next_b)
        current_node = next_b

    # Remove 'start' and 'end' nodes from the generated sentence
    sentence = sentence[1:-1]

    # Print the generated sentence
    generated_sentence = ' '.join(sentence)
    print("Generated Sentence:", generated_sentence)
