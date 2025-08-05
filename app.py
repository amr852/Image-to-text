import os
from dotenv import load_dotenv, find_dotenv
from transformers import pipeline
import requests
import streamlit as st

from langchain_ollama import ChatOllama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate


load_dotenv(find_dotenv())
HUGGINFACE_HUB_API_TOKEN = os.getenv("HUGGINFACE_HUB_API_TOKEN")

def image_to_text(image_path):
    pipe = pipeline(
        "image-to-text",
        model="Salesforce/blip-image-captioning-large",
        max_new_tokens=1000,
    )
    text = pipe(image_path)[0]["generated_text"]
    print(f"Image Captioning:: {text}")
    return text


llm = ChatOllama(model="llama3", temperature=0.7)

def generate_recipe(ingredients):
    template = """
    You are a highly knowledgeable nutritionist, bodybuilder, and chef. You help people make quick, healthy meals.

    Ingredients provided: {ingredients}

    Based on these ingredients, suggest a healthy recipe that:
    - Takes 5–10 minutes
    - Builds muscle, burns fat
    - Adds a few complementary ingredients if fewer than 3 provided

    Format the response like this:
    **Meal Name**

    **Best For:** [Meal category]

    ### Preparation Time
    **Difficulty:** Easy

    **Ingredients**
    - List ingredients

    **Kitchen Tools Needed**
    - List tools

    **Instructions**
    1. Step-by-step

    **Macros**
    - Total calories
    - Breakdown of each ingredient
    - Macros (protein, carbs, fat)
    """

    prompt = PromptTemplate(template=template, input_variables=["ingredients"])
    recipe_chain = LLMChain(llm=llm, prompt=prompt, verbose=True)
    recipe = recipe_chain.run(ingredients)
    return recipe

def text_to_speech(text):
    API_URL = "https://api-inference.huggingface.co/models/facebook/fastspeech2-en-ljspeech"
    headers = {"Authorization": f"Bearer {HUGGINFACE_HUB_API_TOKEN}"}
    payload = {"inputs": text}
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.content
  
def main():
    st.title("Image To Recipe 👨🏾‍🍳")
    st.header("Upload an image and get a recipe")

    upload_file = st.file_uploader("Choose an image:", type=["jpg", "png"])

    if upload_file is not None:
        file_bytes = upload_file.getvalue()
        with open(upload_file.name, "wb") as file:
            file.write(file_bytes)

        st.image(upload_file, caption="The uploaded image", use_column_width=True)

        with st.spinner("Analyzing image and generating recipe..."):
            ingredients = image_to_text(upload_file.name)
            audio = text_to_speech(ingredients)
            with open("audio.flac", "wb") as file:
                file.write(audio)

            recipe = generate_recipe(ingredients)

        with st.expander("🧾 Ingredients Identified"):
            st.write(ingredients)

        with st.expander("👨‍🍳 Recipe"):
            st.write(recipe)

        st.audio("audio.flac")

if __name__ == "__main__":
    main()
