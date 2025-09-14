**Delhi NCR Property Price Prediction**

**Overview**
This project uses machine learning to predict residential property prices in Delhi NCR, India. It automatically cleans and processes raw listing data and trains several ML models, selecting the best one for high-quality price estimation. The entire workflow is robust, handles messy/raw datasets, and produces a use-anywhere model (best_property_model.pkl).

**Features**
* Predicts current property prices for apartments/houses in Delhi NCR
* Inputs: Area (sqft), Number of Bedrooms (BHK), Price per Sqft
* Automatic Data Cleaning: Handles missing, dirty, or messy real-estate data
* Model Training: Tests Linear Regression, Random Forest, and Decision Tree
* Smart Feature Engineering: Estimates missing area from BHK, parses messy strings
* Model Selection: Trains all models and saves the one with the best R² score
* Extensible: Ready for integration with web apps, APIs, analysis tools

**Workflow**
1. Data Loading: Reads property data from CSV (consolidated_properties_clean.csv)
2. Cleaning: Extracts/estimates area, parses BHK, handles incomplete data
3. Feature Engineering: Builds training matrix with area, BHK, price per sqft
4. Model Training: Trains and evaluates three models, selects the best
5. Model Saving: Saves best model as best_property_model.pkl for reuse
6. Ready for Prediction: Use the saved model in any Python environment

**How to Run**

just write : "python main.py" , in your command prompt.

* Make sure consolidated_properties_clean.csv is present in your directory or update the path inside the script.

**Example: Predicting a Property Price**
To use your saved model (best_property_model.pkl):
*run the get_predictions.py file , modify the code by entering your desired data and you'll get the output.

**Use Cases**
* Instant property price evaluation for buyers/sellers
* Real estate investment analysis
* Automated listing price setting
* Comparative pricing for similar properties

**Model Details**

* Input Features: Area (sqft), BHK, Price/Sqft
* Output: Predicted property price in INR
* Algorithms: Linear Regression, Decision Tree, Random Forest (auto-selection)
* Region: Delhi NCR (India)
* Data Sources: Magicbricks, CommonFloor (scraped data)
* Trained Samples: ~35 real estate listings

**Limitations**
* Not for future price prediction (use current market rates)
* Limited to Delhi NCR residential properties
* No pincode/locality/amenities/age-of-property as input (can be extended)
* Not trained to handle commercial properties

**About**
Built by an 17-year-old AI/data science learner for property data in India.
This was my first project to get an idea on how things does work in real life.
Wish me luck for my future projects.

Thank you!