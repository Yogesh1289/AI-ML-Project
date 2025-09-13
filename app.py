import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# --- Streamlit App Settings ---
st.set_page_config(page_title="E-Commerce Recommendation Engine", layout="wide")

st.title("🛒 E-Commerce Product Recommendation Engine for Cross-Selling")

# --- Upload or Use Sample Data ---
st.sidebar.header("Upload Transactions Data")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    transactions = pd.read_csv(uploaded_file, header=None).values.tolist()
else:
    st.sidebar.write("Using sample dataset...")
    transactions = [
        ['milk', 'bread', 'butter'],
        ['bread', 'butter'],
        ['milk', 'bread'],
        ['milk', 'bread', 'butter', 'eggs'],
        ['bread', 'eggs'],
        ['milk', 'bread', 'butter'],
        ['butter', 'eggs'],
        ['milk', 'bread'],
        ['bread', 'butter'],
        ['milk', 'eggs'],
    ]

# --- Preprocess Transactions ---
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_array, columns=te.columns_)

# --- Frequent Itemsets & Rules ---
min_support = st.sidebar.slider("Min Support", 0.1, 1.0, 0.3, 0.05)
min_lift = st.sidebar.slider("Min Lift", 1.0, 5.0, 1.0, 0.1)

frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
rules = rules.sort_values(by="lift", ascending=False)

st.subheader("📌 Frequent Itemsets")
st.dataframe(frequent_itemsets)

st.subheader("📌 Association Rules")
st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# --- Recommendation ---
st.subheader("🔎 Get Recommendations")
product = st.text_input("Enter a product (e.g., milk, bread):")

def get_recommendations(product, rules_df, top_n=5):
    filtered = rules_df[rules_df['antecedents'].apply(lambda x: product in x)]
    return filtered[['antecedents','consequents','support','confidence','lift']].head(top_n)

if product:
    recs = get_recommendations(product, rules)
    if not recs.empty:
        st.write(f"Recommended products for **{product}** buyers:")
        st.dataframe(recs)
    else:
        st.warning(f"No recommendations found for '{product}'")

# --- Visualization: Frequent Itemsets ---
st.subheader("📊 Frequent Itemsets Visualization")
if not frequent_itemsets.empty:
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)
    plt.figure(figsize=(7,4))
    sns.barplot(
        data=frequent_itemsets[frequent_itemsets['length']>1],
        x='support', y=frequent_itemsets['itemsets'].astype(str), palette="viridis"
    )
    plt.title("Frequent Itemsets")
    plt.xlabel("Support")
    plt.ylabel("Itemsets")
    st.pyplot(plt)

# --- Visualization: Network Graph ---
st.subheader("🌐 Network Graph of Rules")

def plot_rules_network(rules_df, top_n=5):
    G = nx.DiGraph()
    top_rules = rules_df.head(top_n)
    for _, row in top_rules.iterrows():
        for a in row['antecedents']:
            for c in row['consequents']:
                G.add_edge(a, c, weight=row['lift'])

    pos = nx.spring_layout(G, k=1)
    plt.figure(figsize=(6,5))
    nx.draw(G, pos, with_labels=True, node_size=2000, node_color="lightblue",
            font_size=10, font_weight="bold", arrowsize=15)
    labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels={k: f"{v:.2f}" for k,v in labels.items()})
    return plt

if not rules.empty:
    st.pyplot(plot_rules_network(rules, top_n=6))
