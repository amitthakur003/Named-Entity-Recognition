# This script will create a Streamlit web app for testing the trained model
import streamlit as st
import pandas as pd
import json
import os
from ner_model import NERModel
import plotly.express as px
import plotly.graph_objects as go

def load_model():
    """
    Load the trained NER model
    """
    ner_model = NERModel()
    
    if ner_model.load_trained_model():
        return ner_model
    else:
        st.error("No trained model found! Please run 'python train_model.py' first.")
        return None

def analyze_text(ner_model, text):
    """
    Analyze text and return entities
    """
    if not text.strip():
        return []
    
    entities = ner_model.predict_entities(text)
    return entities

def create_entity_visualization(entities):
    """
    Create a visualization of detected entities
    """
    if not entities:
        return None
    
  
    entity_counts = {}
    for entity in entities:
        label = entity['label']
        entity_counts[label] = entity_counts.get(label, 0) + 1
    
    # Create bar chart kyuki bhot time bacha hai jk
    fig = px.bar(
        x=list(entity_counts.keys()),
        y=list(entity_counts.values()),
        title="Entity Types Detected",
        labels={'x': 'Entity Type', 'y': 'Count'},
        color=list(entity_counts.values()),
        color_continuous_scale='viridis'
    )
    
    return fig

def highlight_entities(text, entities):
    """
    Highlight entities in text with HTML
    """
    if not entities:
        return text
    
  
    sorted_entities = sorted(entities, key=lambda x: x['start'], reverse=True)
    
    highlighted_text = text
    
    for entity in sorted_entities:
        start = entity['start']
        end = entity['end']
        entity_text = entity['text']
        label = entity['label']
        
       
        color_map = {
            'PERSON': '#ff6b6b',
            'ORG': '#4ecdc4',
            'LOC': '#45b7d1',
            'FAC': '#96ceb4',
            'PRODUCT': '#feca57',
            'EVENT': '#ff9ff3',
            'WORK_OF_ART': '#54a0ff',
            'LAW': '#5f27cd',
            'LANGUAGE': '#00d2d3',
            'DATE': '#ff9f43',
            'TIME': '#10ac84',
            'PERCENT': '#ee5a24',
            'MONEY': '#ff6348',
            'QUANTITY': '#ff3838',
            'ORDINAL': '#ff9f43',
            'CARDINAL': '#ff6348'
        }
        
        color = color_map.get(label, '#95a5a6')
        
        replacement = f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px; color: white; font-weight: bold;" title="{label}">{entity_text}</span>'
        
        highlighted_text = highlighted_text[:start] + replacement + highlighted_text[end:]
    
    return highlighted_text

def main():
    """
    Main Streamlit app
    """
    st.set_page_config(
        page_title="NER Model Test Interface",
        page_icon="",
        layout="wide"
    )
    
    st.title(" Named Entity Recognition (NER) Model")
    st.markdown("---")
    
 
    ner_model = load_model()
    if ner_model is None:
        st.stop()
    
   
    st.sidebar.title("Options")
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["Single Text", "Batch Analysis", "Sample Texts"]
    )
    
    if analysis_type == "Single Text":
        st.header("Single Text Analysis")
        
        # Text input
        text_input = st.text_area(
            "Enter text to analyze:",
            height=150,
            placeholder="Enter your text here... For example: Apple CEO Tim Cook visited San Francisco."
        )
        
        if st.button("Analyze Text"):
            if text_input.strip():
                with st.spinner("Analyzing text..."):
                    entities = analyze_text(ner_model, text_input)
                
               
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Analysis Results")
                    
                    if entities:
                       
                        df = pd.DataFrame(entities)
                        st.dataframe(df, use_container_width=True)
                        
                     
                        st.subheader("Highlighted Text")
                        highlighted = highlight_entities(text_input, entities)
                        st.markdown(highlighted, unsafe_allow_html=True)
                    else:
                        st.info("No entities detected in the text.")
                
                with col2:
                    st.subheader("Entity Statistics")
                    if entities:
                       
                        entity_counts = {}
                        for entity in entities:
                            label = entity['label']
                            entity_counts[label] = entity_counts.get(label, 0) + 1
                        
                      
                        for label, count in entity_counts.items():
                            st.metric(label, count)
                        
                       
                        fig = create_entity_visualization(entities)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No entities to visualize.")
    
    elif analysis_type == "Batch Analysis":
        st.header("Batch Analysis")
        
       
        uploaded_file = st.file_uploader(
            "Upload a CSV file with a 'text' column",
            type=['csv']
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                if 'text' not in df.columns:
                    st.error("CSV file must contain a 'text' column!")
                else:
                    st.success(f"Loaded {len(df)} texts from CSV file")
                    
                 
                    if st.button("Analyze All Texts"):
                        results = []
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for i, row in df.iterrows():
                            status_text.text(f"Analyzing text {i+1}/{len(df)}...")
                            text = row['text']
                            entities = analyze_text(ner_model, text)
                            
                            results.append({
                                'text': text,
                                'entities': entities,
                                'entity_count': len(entities)
                            })
                            
                            progress_bar.progress((i + 1) / len(df))
                        
                        status_text.text("Analysis complete!")
                        
                        # Display results
                        st.subheader("Batch Analysis Results")
                        
                        # Summary statistics
                        total_entities = sum(r['entity_count'] for r in results)
                        avg_entities = total_entities / len(results) if results else 0
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Texts", len(results))
                        col2.metric("Total Entities", total_entities)
                        col3.metric("Avg Entities per Text", f"{avg_entities:.1f}")
                        
                      
                        results_df = pd.DataFrame([
                            {
                                'Text': r['text'][:100] + "..." if len(r['text']) > 100 else r['text'],
                                'Entity Count': r['entity_count'],
                                'Entities': ", ".join([f"{e['text']}({e['label']})" for e in r['entities']])
                            }
                            for r in results
                        ])
                        
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Download results
                        results_json = json.dumps(results, indent=2)
                        st.download_button(
                            label="Download Results as JSON",
                            data=results_json,
                            file_name="ner_batch_results.json",
                            mime="application/json"
                        )
                        
            except Exception as e:
                st.error(f"Error reading CSV file: {e}")
    
    elif analysis_type == "Sample Texts":
        st.header("Sample Text Analysis")
        
        sample_texts = [
            "Apple CEO Tim Cook announced new products at the headquarters in Cupertino, California.",
            "Microsoft's Bill Gates visited New York City for a technology conference.",
            "Google's Sundar Pichai spoke at the annual meeting in San Francisco.", # Demo set got by google searches
            "Tesla CEO Elon Musk tweeted about the company's new factory in Austin, Texas.",
            "Amazon founder Jeff Bezos discussed e-commerce trends in Seattle, Washington."
        ]
        
        selected_text = st.selectbox(
            "Choose a sample text:",
            sample_texts
        )
        
        if st.button("Analyze Sample Text"):
            with st.spinner("Analyzing..."):
                entities = analyze_text(ner_model, selected_text)
            
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Analysis Results")
                
                if entities:
                    df = pd.DataFrame(entities)
                    st.dataframe(df, use_container_width=True)
                    
                   
                    st.subheader("Highlighted Text")
                    highlighted = highlight_entities(selected_text, entities)
                    st.markdown(highlighted, unsafe_allow_html=True)
                else:
                    st.info("No entities detected in this sample text.")
            
            with col2:
                st.subheader("Entity Statistics")
                if entities:
                    entity_counts = {}
                    for entity in entities:
                        label = entity['label']
                        entity_counts[label] = entity_counts.get(label, 0) + 1
                    
                    for label, count in entity_counts.items():
                        st.metric(label, count)
                    
                  
                    fig = create_entity_visualization(entities)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No entities to visualize.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
        <p>Made by Amit Thakur</p>
        <p>Named Entity Recognition (NER) Model</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main() 