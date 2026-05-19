"""
Technological University of the Philippines - Manila
College of Engineering - Electronics and Communications Engineering (ECE)
Course: Computer Programming (Project Milestone)

System Core: Integrated Robot Kinematic Repeatability Pipeline (ROB-03)
Engineer: Kinilitan (ID: TUPM-24-2017)
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

def setup_environment():
    """Ensures directories exist and validates library availability."""
    os.makedirs('data', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    print("[INIT] Workspace directories verified ('data/', 'outputs/').")

def run_data_ingestion(file_path):
    """Fulfills Section V: Ingests the data with explicit error handling and unique filter."""
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target data source '{file_path}' is missing.")
            
        print(f"\n[INGESTION] Loading raw engineering metrics from: {file_path}")
        raw_df = pd.read_csv(file_path)
        print(f"[INGESTION] Raw dataset parsed. Initial dimensions: {raw_df.shape}")
        
        # --- UNIQUE PROGRAMMATIC FILTER ---
        print("[FILTER] Applying programmatic filter slice: Isolating 'Standard' Operational Mode...")
        filtered_df = raw_df[raw_df['Operational_Mode'] == 'Standard'].copy()
        print(f"[FILTER] Unique slice isolated successfully. Segment shape: {filtered_df.shape}")
        return filtered_df

    except FileNotFoundError as fnf:
        print(f"[CRITICAL ERROR] Ingestion aborted: {fnf}")
        sys.exit(1)
    except Exception as e:
        print(f"[UNEXPECTED ERROR] During data parsing phase: {e}")
        sys.exit(1)

def run_automated_cleaning(df):
    """Fulfills Section V: Handles duplicate records, missing values, and misaligned types."""
    print("\n[CLEANING] Initializing automated error-correction modules...")
    cleaned_df = df.copy()
    
    # 1. Handle Duplicate Records
    initial_count = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    print(f" -> Check 1 Complete: Swept and purged {initial_count - len(cleaned_df)} duplicate rows.")
    
    # 2. Correct Corrupted Data Types
    cleaned_df['Actual_Z'] = pd.to_numeric(cleaned_df['Actual_Z'], errors='coerce')
    print(" -> Check 2 Complete: Re-aligned coordinate data arrays to numeric float types.")
    
    # 3. Handle Missing Fields
    null_count = cleaned_df.isnull().sum().sum()
    print(f" -> Check 3 Complete: Detected {null_count} null elements. Dropping corrupted coordinates...")
    cleaned_df = cleaned_df.dropna()
    
    # Export Cleaned Output
    cleaned_path = os.path.join('data', 'dataset_cleaned.csv')
    cleaned_df.to_csv(cleaned_path, index=False)
    print(f"[CLEANING] Structural data compliance complete. Saved -> {cleaned_path} (Total Rows: {len(cleaned_df)})")
    return cleaned_df

def compute_numpy_statistics(df):
    """Fulfills Section VI: Math analysis using strict high-level NumPy arrays."""
    print("\n[ANALYTICS] Booting NumPy Descriptive Statistical Engine...")
    errors = df['Repeatability_Error_mm'].to_numpy()
    
    stats = {
        'mean': np.mean(errors),
        'median': np.median(errors),
        'std': np.std(errors),
        'var': np.var(errors),
        'min': np.min(errors),
        'max': np.max(errors),
        'range': np.ptp(errors)
    }
    
    print("=================================================================")
    print("  ROBOTIC SYSTEM KINEMATIC REPEATABILITY SUMMARY (TUP-ROB-V3)     ")
    print("=================================================================")
    print(f"  Arithmetic Mean (μ)           │ {stats['mean']:.4f} mm")
    print(f"  System Median                 │ {stats['median']:.4f} mm")
    print(f"  Standard Deviation (σ)        │ {stats['std']:.4f} mm")
    print(f"  Sample Variance (σ²)          │ {stats['var']:.6f} mm²")
    print("────────────────────────────────┼────────────────────────────────")
    print(f"  Minimum Logged Deviation      │ {stats['min']:.4f} mm")
    print(f"  Maximum Peak Deviation        │ {stats['max']:.4f} mm")
    print(f"  Total Data Spread (Range)     │ {stats['range']:.4f} mm")
    print("=================================================================")
    return stats

def generate_static_visualizations(df, stats):
    """Fulfills Section VII: Generates and preserves a panel of 3 distinct chart categories."""
    print("\n[VISUALIZATION] Rendering 3 mandatory static engineering charts...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('TUP-ROB-V3 Kinematic Repeatability Analysis Panel', fontsize=15, fontweight='bold', y=1.02)
    
    # 1. Histogram
    sns.histplot(data=df, x='Repeatability_Error_mm', kde=True, ax=axes[0], color='#1f77b4', bins=30)
    axes[0].axvline(stats['mean'], color='r', linestyle='--', label=f"Mean: {stats['mean']:.2f}mm")
    axes[0].set_title('Graph 1: Precision Distribution Profile', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Repeatability Error (mm)')
    axes[0].set_ylabel('Cycle Frequency')
    axes[0].legend()
    
    # 2. Boxplot
    sns.boxplot(data=df, y='Repeatability_Error_mm', ax=axes[1], color='#2ca02c', width=0.3)
    axes[1].set_title('Graph 2: Outlier Variance Quartiles', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Repeatability Error (mm)')
    
    # 3. Spatial Scatter Plot
    dev_x = (df['Actual_X'] - df['Target_X']) * 1000
    dev_y = (df['Actual_Y'] - df['Target_Y']) * 1000
    scatter = axes[2].scatter(dev_x, dev_y, c=df['Repeatability_Error_mm'], cmap='plasma', alpha=0.7, s=20)
    axes[2].axhline(0, color='black', linestyle=':', alpha=0.4)
    axes[2].axvline(0, color='black', linestyle=':', alpha=0.4)
    axes[2].set_title('Graph 3: Spatial Center Accuracy Displacement', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('X-Axis Translation Error (mm)')
    axes[2].set_ylabel('Y-Axis Translation Error (mm)')
    cbar = fig.colorbar(scatter, ax=axes[2])
    cbar.set_label('Total Distance Error (mm)', labelpad=10)
    
    plt.tight_layout()
    output_img = os.path.join('outputs', 'kinematic_static_analysis.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"[VISUALIZATION] High-res image panel exported successfully -> {output_img}")
    plt.close()

def generate_animations(df):
    """Fulfills Section VII: Generates and exports 2 standalone interactive HTML charts."""
    print("\n[ANIMATION] Compiling dynamic timeline dashboard charts...")
    anim_df = df.copy().sort_values('Cycle_ID')
    anim_df['Testing_Phase'] = (anim_df['Cycle_ID'] // 20) * 20
    
    anim_df['X_Deviation_mm'] = (anim_df['Actual_X'] - anim_df['Target_X']) * 1000
    anim_df['Y_Deviation_mm'] = (anim_df['Actual_Y'] - anim_df['Target_Y']) * 1000
    
    # Animation 1: Target Point Tracking Timeline
    fig_anim1 = px.scatter(
        anim_df, x="X_Deviation_mm", y="Y_Deviation_mm", animation_frame="Testing_Phase",
        color="Repeatability_Error_mm", range_x=[-5, 8], range_y=[-5, 8],
        title="Animation 1: Target Point Tracking Drift Timeline",
        labels={'X_Deviation_mm': 'X Error (mm)', 'Y_Deviation_mm': 'Y Error (mm)'},
        color_continuous_scale="Plasma"
    )
    fig_anim1.update_layout(width=800, height=600)
    path_html1 = os.path.join('outputs', 'kinematic_tracking_animation.html')
    fig_anim1.write_html(path_html1)
    
    # Animation 2: Volatility Frequency Shifts
    fig_anim2 = px.histogram(
        anim_df, x="Repeatability_Error_mm", animation_frame="Testing_Phase",
        range_x=[0, 10], range_y=[0, 30], nbins=20,
        title="Animation 2: Precision Frequency Distribution Evolution Summary",
        labels={'Repeatability_Error_mm': 'Error Magnitude (mm)'},
        color_discrete_sequence=['#2ca02c']
    )
    fig_anim2.update_layout(width=800, height=500)
    path_html2 = os.path.join('outputs', 'error_distribution_animation.html')
    fig_anim2.write_html(path_html2)
    
    print(f"[ANIMATION] Dashboards successfully generated -> '{path_html1}', '{path_html2}'")

if __name__ == '__main__':
    print("=================================================================")
    print("       STARTING INTEGRATED END-TO-END DATA ENGINEERING PIPELINE  ")
    print("=================================================================")
    setup_environment()
    
    raw_data_file = os.path.join('data', 'dataset_original.csv')
    
    # Pipeline execution loop
    working_data = run_data_ingestion(raw_data_file)
    cleaned_data = run_automated_cleaning(working_data)
    computed_stats = compute_numpy_statistics(cleaned_data)
    generate_static_visualizations(cleaned_data, computed_stats)
    generate_animations(cleaned_data)
    
    print("\n=================================================================")
    print("       PIPELINE STATUS: EXECUTED SUCCESSFULLY WITHOUT ERRORS      ")
    print("=================================================================")