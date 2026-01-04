import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Page configuration
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main-title {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 1rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1.5rem;
            border-radius: 0.5rem;
            border-left: 4px solid #1f77b4;
        }
        .high-score {
            color: #28a745;
            font-weight: bold;
        }
        .low-score {
            color: #dc3545;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📄 AI Resume Screening System</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Minimum similarity score to consider a candidate"
    )
    st.divider()
    st.info("Upload your Resume CSV file and enter a job description to get started.")

# Text processing functions
@st.cache_resource
def get_stop_words():
    return set(stopwords.words('english'))

def clean_text(text):
    """Clean and preprocess text"""
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    stop_words = get_stop_words()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def screen_resumes(resumes_list, job_description, threshold=0.25):
    """Screen resumes against job description"""
    # Clean the data
    cleaned_resumes = [clean_text(resume) for resume in resumes_list]
    cleaned_job = clean_text(job_description)
    
    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform([cleaned_job] + cleaned_resumes)
    
    # Calculate similarity scores
    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    ).flatten()
    
    # Create results DataFrame
    results = pd.DataFrame({
        'Resume_Index': range(1, len(similarity_scores) + 1),
        'Similarity_Score': similarity_scores
    })
    
    # Sort by similarity score
    ranked_resumes = results.sort_values(
        by='Similarity_Score',
        ascending=False
    )
    
    # Filter by threshold
    selected_candidates = ranked_resumes[
        ranked_resumes['Similarity_Score'] > threshold
    ]
    
    return ranked_resumes, selected_candidates

# Main app
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📤 Upload Resume Data")
    uploaded_file = st.file_uploader(
        "Upload CSV file with resumes",
        type=['csv'],
        help="CSV file should have a 'Resume_str' column containing resume text"
    )

with col2:
    st.subheader("💼 Job Description")
    job_description = st.text_area(
        "Enter the job description",
        height=150,
        placeholder="e.g., Looking for a Data Science candidate with experience in Python, Machine Learning, Data Analysis, etc.",
        help="Describe the job requirements and desired skills"
    )

# Process data
if uploaded_file is not None and job_description:
    try:
        # Load CSV
        df = pd.read_csv(uploaded_file)
        
        # Validate CSV structure
        if 'Resume_str' not in df.columns:
            st.error("❌ CSV file must contain a 'Resume_str' column")
            st.info("Available columns: " + ", ".join(df.columns.tolist()))
        else:
            # Get resume list
            resumes_list = df['Resume_str'].astype(str).tolist()
            
            # Show processing info
            st.info(f"Processing {len(resumes_list)} resumes...")
            
            # Screen resumes
            ranked_resumes, selected_candidates = screen_resumes(
                resumes_list,
                job_description,
                threshold=similarity_threshold
            )
            
            # Display metrics
            st.divider()
            st.subheader("📊 Screening Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Total Resumes",
                    len(resumes_list),
                    delta=None
                )
            
            with col2:
                st.metric(
                    "Qualified Candidates",
                    len(selected_candidates),
                    delta=f"{(len(selected_candidates)/len(resumes_list)*100):.1f}%"
                )
            
            with col3:
                avg_score = ranked_resumes['Similarity_Score'].mean()
                st.metric(
                    "Average Score",
                    f"{avg_score:.3f}",
                    delta=None
                )
            
            with col4:
                max_score = ranked_resumes['Similarity_Score'].max()
                st.metric(
                    "Best Match Score",
                    f"{max_score:.3f}",
                    delta=None
                )
            
            st.divider()
            
            # Display top candidates
            if len(selected_candidates) > 0:
                st.subheader(f"✅ Top Qualified Candidates (Score > {similarity_threshold})")
                
                # Create a display dataframe
                display_df = selected_candidates.copy()
                display_df['Similarity_Score'] = display_df['Similarity_Score'].apply(lambda x: f"{x:.4f}")
                display_df.reset_index(drop=True, inplace=True)
                display_df.index = display_df.index + 1
                
                st.dataframe(
                    display_df,
                    width='stretch',
                    column_config={
                        "Resume_Index": st.column_config.NumberColumn("Resume Index"),
                        "Similarity_Score": st.column_config.TextColumn("Match Score")
                    }
                )
                
                # Download results
                csv = display_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Qualified Candidates",
                    data=csv,
                    file_name="qualified_candidates.csv",
                    mime="text/csv"
                )
            else:
                st.warning(f"⚠️ No candidates found with similarity score above {similarity_threshold}. Try lowering the threshold.")
            
            st.divider()
            
            # Display all ranked resumes
            with st.expander("📈 View All Ranked Resumes", expanded=False):
                all_df = ranked_resumes.copy()
                all_df['Similarity_Score'] = all_df['Similarity_Score'].apply(lambda x: f"{x:.4f}")
                all_df.reset_index(drop=True, inplace=True)
                all_df.index = all_df.index + 1
                
                st.dataframe(
                    all_df,
                    width='stretch',
                    column_config={
                        "Resume_Index": st.column_config.NumberColumn("Resume Index"),
                        "Similarity_Score": st.column_config.TextColumn("Match Score")
                    }
                )
                
                # Download all results
                csv_all = all_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download All Rankings",
                    data=csv_all,
                    file_name="all_ranked_resumes.csv",
                    mime="text/csv"
                )
            
            # Statistics section
            st.divider()
            with st.expander("📉 View Statistics", expanded=False):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Score Distribution Statistics:**")
                    stats_data = {
                        'Metric': ['Min Score', 'Max Score', 'Mean Score', 'Median Score', 'Std Dev'],
                        'Value': [
                            f"{ranked_resumes['Similarity_Score'].min():.4f}",
                            f"{ranked_resumes['Similarity_Score'].max():.4f}",
                            f"{ranked_resumes['Similarity_Score'].mean():.4f}",
                            f"{ranked_resumes['Similarity_Score'].median():.4f}",
                            f"{ranked_resumes['Similarity_Score'].std():.4f}"
                        ]
                    }
                    st.dataframe(pd.DataFrame(stats_data), width='stretch', hide_index=True)
                
                with col2:
                    st.write("**Candidates by Score Range:**")
                    ranges = [
                        (0.75, 1.0, "90-100% Match"),
                        (0.5, 0.75, "75-90% Match"),
                        (0.25, 0.5, "50-75% Match"),
                        (0.0, 0.25, "Below 50% Match")
                    ]
                    
                    range_data = []
                    for min_val, max_val, label in ranges:
                        count = len(ranked_resumes[
                            (ranked_resumes['Similarity_Score'] >= min_val) &
                            (ranked_resumes['Similarity_Score'] < max_val)
                        ])
                        range_data.append({'Range': label, 'Count': count})
                    
                    st.dataframe(pd.DataFrame(range_data), width='stretch', hide_index=True)
    
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.info("Please ensure your CSV file has a 'Resume_str' column with resume text.")

else:
    # Show welcome message
    col1, col2, col3 = st.columns(3)
    with col2:
        st.warning("👈 Please upload a CSV file and enter a job description to get started")
        st.markdown("""
        ### How it works:
        1. **Upload CSV**: Your resume file should contain a 'Resume_str' column
        2. **Enter Job Description**: Describe the ideal candidate and requirements
        3. **Review Results**: See ranked candidates with similarity scores
        4. **Download Results**: Export qualified candidates as CSV
        
        ### Features:
        - 🎯 Automatic resume screening using AI
        - 📊 Similarity scoring based on job description
        - 📥 Download qualified candidates
        - 📈 View detailed statistics
        """)
