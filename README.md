# AI Resume Screening System - Frontend

This is a Streamlit-based web application for screening resumes using AI and machine learning.

## Features

- 📤 **Upload Resume CSV**: Load your resume dataset
- 💼 **Job Description Input**: Enter the job requirements
- 🎯 **AI-Powered Screening**: Uses TF-IDF and cosine similarity
- 📊 **Ranking & Statistics**: View detailed results and metrics
- 📥 **Export Results**: Download qualified candidates

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Open Command Prompt/PowerShell** in the project directory

2. **Create a virtual environment** (recommended):
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

### Running the Application

```powershell
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the App

1. **Upload CSV File**: 
   - Your CSV must have a column named `Resume_str` containing resume text
   - You can use your provided `Resume.csv` file

2. **Enter Job Description**:
   - Type or paste the job description in the text area
   - Include desired skills and qualifications

3. **View Results**:
   - See qualified candidates ranked by similarity score
   - Adjust the similarity threshold using the slider in the sidebar

4. **Download Results**:
   - Click "Download Qualified Candidates" button
   - Results will be saved as CSV file

## CSV File Format

Your CSV file should look like this:

| Resume_str |
|---|
| John Doe Python Developer... |
| Jane Smith Data Scientist... |
| ... |

The `Resume_str` column should contain the full text of each resume.

## Algorithm

The system uses:
- **TF-IDF Vectorization**: Converts text to numerical features
- **Cosine Similarity**: Measures similarity between job description and resumes
- **Text Preprocessing**: Removes stopwords, numbers, and punctuation

## Configuration

- **Similarity Threshold**: Adjustable slider (0.0 - 1.0)
  - Default: 0.25
  - Higher values = stricter filtering

## Troubleshooting

### "Resume_str column not found"
- Ensure your CSV has exactly a column named `Resume_str`
- Check column names in your CSV file

### Application crashes
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Run in a fresh Python environment

### Slow processing
- Large CSV files may take longer to process
- You can reduce processing time by uploading smaller datasets first

## Support

For issues, please check:
1. CSV file format
2. Python version compatibility
3. All dependencies installed correctly
