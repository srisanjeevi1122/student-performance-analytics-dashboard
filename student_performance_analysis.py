import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
import os

np.random.seed(42)
random.seed(42)

def generate_student_data(n=500):
    first_names = ['John', 'Emma', 'Liam', 'Olivia', 'Noah', 'Ava', 'James', 'Sophia',
                   'Oliver', 'Mia', 'Ethan', 'Charlotte', 'Michael', 'Amelia', 'Alexander',
                   'Harper', 'William', 'Evelyn', 'Benjamin', 'Abigail']
    last_names = ['Smith', 'Johnson', 'Williams', 'Jones', 'Brown', 'Davis', 'Miller',
                  'Wilson', 'Moore', 'Taylor', 'Anderson', 'Thomas', 'Jackson', 'White',
                  'Harris', 'Martin', 'Thompson', 'Garcia', 'Martinez', 'Robinson']

    data = {
        'Student_ID': range(1, n+1),
        'Student_Name': [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(n)],
        'Class': np.random.randint(1, 13, n),
        'Gender': np.random.choice(['Male', 'Female'], n, p=[0.5, 0.5]),
    }

    ability = np.random.normal(0, 1, n)

    maths = 65 + 8 * ability + np.random.normal(0, 12, n)
    science = 68 + 7 * ability + np.random.normal(0, 12, n)
    english = 70 + 6 * ability + np.random.normal(0, 12, n)
    assignment = 60 + 9 * ability + np.random.normal(0, 10, n)
    exam = 65 + 10 * ability + np.random.normal(0, 10, n)

    attendance = 75 + 5 * ability + np.random.normal(0, 12, n)

    data['Maths'] = np.clip(maths, 0, 100).astype(int)
    data['Science'] = np.clip(science, 0, 100).astype(int)
    data['English'] = np.clip(english, 0, 100).astype(int)
    data['Assignment_Score'] = np.clip(assignment, 0, 100).astype(int)
    data['Exam_Score'] = np.clip(exam, 0, 100).astype(int)
    data['Attendance_Percentage'] = np.clip(attendance, 0, 100).astype(int)

    df = pd.DataFrame(data)

    numeric_cols = ['Maths', 'Science', 'English', 'Assignment_Score', 'Exam_Score', 'Attendance_Percentage']
    for col in numeric_cols:
        missing_idx = np.random.choice(df.index, size=int(0.05 * n), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df

df = generate_student_data(500)

df.to_csv('student_performance_data.csv', index=False)
print("✅ Data generated and saved to 'student_performance_data.csv'")

print("\n--- DATA CLEANING ---")
print(f"Initial shape: {df.shape}")
print(f"Missing values per column:\n{df.isnull().sum()}")

numeric_cols = ['Maths', 'Science', 'English', 'Assignment_Score', 'Exam_Score', 'Attendance_Percentage']
for col in numeric_cols:
    median_val = df[col].median()
    df[col].fillna(median_val, inplace=True)

df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)

print("Missing values handled (numeric → median, categorical → mode).")
print(f"Shape after cleaning: {df.shape}")

df['Total_Score'] = df[['Maths', 'Science', 'English', 'Assignment_Score', 'Exam_Score']].mean(axis=1)

def segment_score(score):
    if score >= 80:
        return 'High'
    elif score >= 60:
        return 'Medium'
    else:
        return 'Low'

df['Performance_Segment'] = df['Total_Score'].apply(segment_score)

def attendance_group(pct):
    if pct >= 90:
        return 'Excellent'
    elif pct >= 75:
        return 'Good'
    elif pct >= 60:
        return 'Average'
    else:
        return 'Poor'

df['Attendance_Group'] = df['Attendance_Percentage'].apply(attendance_group)

print("\n✅ Feature engineering complete: Total_Score, Performance_Segment, Attendance_Group added.")

print("\n--- DESCRIPTIVE STATISTICS ---")
print(df.describe())

print("\n--- CORRELATION MATRIX ---")
numeric_df = df[['Maths', 'Science', 'English', 'Assignment_Score', 'Exam_Score', 'Attendance_Percentage', 'Total_Score']]
corr_matrix = numeric_df.corr()
print(corr_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix of Student Performance Metrics')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()
print("✅ Correlation heatmap saved as 'correlation_heatmap.png'")

print("\n--- PERFORMANCE SEGMENTATION ---")
segment_counts = df['Performance_Segment'].value_counts()
print(segment_counts)

print("\n--- ATTENDANCE ANALYSIS ---")
attendance_perf = df.groupby('Attendance_Group')['Total_Score'].mean().sort_values(ascending=False)
print("Average Total Score by Attendance Group:")
print(attendance_perf)

os.makedirs('visualizations', exist_ok=True)

subject_means = df[['Maths', 'Science', 'English']].mean()
plt.figure(figsize=(8, 5))
sns.barplot(x=subject_means.index, y=subject_means.values, palette='viridis')
plt.title('Average Subject Scores', fontsize=14)
plt.ylabel('Average Score')
plt.ylim(0, 100)
for i, v in enumerate(subject_means.values):
    plt.text(i, v+1, f'{v:.1f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig('visualizations/subject_wise_performance.png')
plt.close()
print("✅ Subject-wise performance plot saved.")

plt.figure(figsize=(8, 5))
sns.histplot(df['Attendance_Percentage'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Attendance Percentage')
plt.xlabel('Attendance %')
plt.ylabel('Frequency')
plt.axvline(df['Attendance_Percentage'].mean(), color='red', linestyle='--', label=f'Mean: {df["Attendance_Percentage"].mean():.1f}%')
plt.legend()
plt.tight_layout()
plt.savefig('visualizations/attendance_distribution.png')
plt.close()
print("✅ Attendance distribution plot saved.")

top10 = df.nlargest(10, 'Total_Score')[['Student_Name', 'Total_Score', 'Class']]
plt.figure(figsize=(10, 6))
sns.barplot(data=top10, x='Total_Score', y='Student_Name', palette='rocket')
plt.title('Top 10 Students by Overall Performance', fontsize=14)
plt.xlabel('Total Score')
plt.ylabel('Student Name')
for i, v in enumerate(top10['Total_Score']):
    plt.text(v+0.5, i, f'{v:.1f}', va='center')
plt.tight_layout()
plt.savefig('visualizations/top_10_students.png')
plt.close()
print("✅ Top 10 students plot saved.")

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Attendance_Percentage', y='Total_Score', hue='Performance_Segment', palette='Set1', alpha=0.7)
sns.regplot(data=df, x='Attendance_Percentage', y='Total_Score', scatter=False, color='black', line_kws={'linestyle':'--'})
plt.title('Total Score vs Attendance Percentage')
plt.xlabel('Attendance %')
plt.ylabel('Total Score')
plt.legend(title='Performance')
plt.tight_layout()
plt.savefig('visualizations/marks_vs_attendance.png')
plt.close()
print("✅ Marks vs Attendance plot saved.")

gender_perf = df.groupby('Gender')[['Maths', 'Science', 'English', 'Total_Score']].mean().reset_index()
gender_melted = gender_perf.melt(id_vars='Gender', var_name='Metric', value_name='Average Score')
plt.figure(figsize=(10, 6))
sns.barplot(data=gender_melted, x='Metric', y='Average Score', hue='Gender', palette='pastel')
plt.title('Average Performance by Gender')
plt.ylim(0, 100)
for container in plt.gca().containers:
    plt.bar_label(container, fmt='%.1f', padding=3)
plt.tight_layout()
plt.savefig('visualizations/gender_comparison.png')
plt.close()
print("✅ Gender comparison plot saved.")

class_perf = df.groupby('Class')['Total_Score'].mean().reset_index()
plt.figure(figsize=(12, 6))
sns.barplot(data=class_perf, x='Class', y='Total_Score', palette='Spectral')
plt.title('Average Total Score by Class')
plt.xlabel('Class')
plt.ylabel('Average Total Score')
plt.ylim(0, 100)
for i, v in enumerate(class_perf['Total_Score']):
    plt.text(i, v+1, f'{v:.1f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig('visualizations/class_wise_performance.png')
plt.close()
print("✅ Class-wise performance plot saved.")

print("\n✅ All visualizations saved in 'visualizations/' folder.")

print("\n" + "="*50)
print("📊 INSIGHTS AND RECOMMENDATIONS")
print("="*50)

corr_attend = df['Attendance_Percentage'].corr(df['Total_Score'])
print(f"1. Correlation between attendance and total score: {corr_attend:.2f}")
if corr_attend > 0.4:
    print("   → Strong positive correlation. Students with better attendance tend to perform better.")
else:
    print("   → Moderate correlation. Attendance is a factor but not the sole determinant.")

print("\n2. Gender Performance:")
gender_avg = df.groupby('Gender')['Total_Score'].mean()
print(f"   Male average: {gender_avg.get('Male', 0):.2f}")
print(f"   Female average: {gender_avg.get('Female', 0):.2f}")
if gender_avg.get('Female', 0) > gender_avg.get('Male', 0):
    print("   → Female students outperform males on average.")
else:
    print("   → Male students outperform females on average.")

subject_avg = df[['Maths', 'Science', 'English']].mean()
best_subject = subject_avg.idxmax()
worst_subject = subject_avg.idxmin()
print(f"\n3. Best performing subject on average: {best_subject} ({subject_avg[best_subject]:.2f})")
print(f"   Worst performing subject: {worst_subject} ({subject_avg[worst_subject]:.2f})")

best_class = df.groupby('Class')['Total_Score'].mean().idxmax()
worst_class = df.groupby('Class')['Total_Score'].mean().idxmin()
print(f"\n4. Best performing class: Class {best_class}")
print(f"   Worst performing class: Class {worst_class}")

print("\n💡 RECOMMENDATIONS:")
print("• Organize extra help sessions for students in the 'Low' performance segment.")
print("• Promote attendance awareness campaigns; consider rewards for high attendance.")
print(f"• Focus on improving performance in {worst_subject} across all classes.")
print("• Consider gender-specific support if gaps are significant (e.g., mentoring).")
print("• Implement early warning systems for students with attendance below 60%.")
print("• Share best practices from top-performing classes with others.")

print("\n✅ Analysis complete. Ready for dashboard building!")