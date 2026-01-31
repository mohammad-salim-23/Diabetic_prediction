import gradio as gr
import pandas as pd
import numpy as np
import pickle

# Load the trained pipeline
with open('diabetes_model.pkl', 'rb') as file:
    model = pickle.load(file)

#  BMI Category Function 
def get_bmi_cat(bmi):
    if bmi < 18.5: return 0
    elif bmi < 25: return 1
    elif bmi < 30: return 2
    else: return 3

#  Prediction Function
def predict_diabetes(pregnancies, glucose, bp, skin, insulin, bmi, dpf, age):
    # Create a dictionary for the original 8 inputs
    input_dict = {
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [bp],
        'SkinThickness': [skin],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [dpf],
        'Age': [age]
    }
    
    df_input = pd.DataFrame(input_dict)
    
    #Feature Engineering (Generating the extra 2 columns)
    df_input['BMI_cat'] = df_input['BMI'].apply(get_bmi_cat)
    df_input['Insulin_log'] = np.log1p(df_input['Insulin'])
    
    # Prediction and Probability
    # The pipeline handles scaling and imputation automatically
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]
    
    if prediction == 1:
        return f"🔴 Result: POSITIVE (Diabetic)\nRisk Probability: {probability*100:.2f}%"
    else:
        return f"🟢 Result: NEGATIVE (Healthy)\nHealthy Probability: {(1-probability)*100:.2f}%"

#Designing the Interface with Sliders and Numbers
interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Slider(0, 20, step=1, label="Pregnancies"),
        gr.Slider(0, 200, label="Glucose Level"),
        gr.Slider(0, 130, label="Blood Pressure"),
        gr.Number(label="Skin Thickness (mm)"),
        gr.Number(label="Insulin Level (mu U/ml)"),
        gr.Slider(0, 70, label="BMI (Body Mass Index)"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Slider(18, 100, step=1, label="Age (Years)")
    ],
    outputs=gr.Textbox(label="Diagnosis Report", lines=3),
    title="🏥 Diabetes Prediction & Risk Analysis System",
    description="Enter patient clinical data to analyze the risk of diabetes. The system uses a Recall-optimized Logistic Regression model.",
    theme="huggingface"
)

#  Launch the App
if __name__ == "__main__":
    interface.launch(share=True)