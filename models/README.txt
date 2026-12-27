Place your 3 trained Keras model files exported from Kaggle into this folder:

- best_cnn.keras     (input: RGB 224x224 scaled to [0, 1])
- resnet50.keras     (input: RGB 224x224 with resnet50.preprocess_input on 0-255)
- densenet121.keras  (input: RGB 224x224 with densenet.preprocess_input on 0-255)

Then launch the app from the Final Project folder with:
    python -m streamlit run app.py
