Stage 0 - Problem Statement
1. In current MovieIQ project, a movie is considered successful when its revenue is greater than its production budget.
The Rule to use is as following binary classification rule:
- Success (1): Revenue > Budget
- Failure (0): Revenue <= Budget
Python logic:
```python
df["success"] = (df["revenue"] > df["budget"]).astype(int)
```
This creates a new target column named "success", where 1 represents a successful movie and 0 represents a movie that did not generate revenue greater than its budget.
This definition provides a measurable financial rule for classifying movies.

2. Predicting film success can help stakeholders make more informed financial and business decisions before investing resources in movie production and distribution.
Stakeholder 1 – Film Studios
Film studios can use movie success predictions to evaluate potential projects, assess financial risks and support production budget decisions.
Stakeholder 2 – Investors
Investors can use predictive insights to assess potential investment opportunities, understand financial risks and make more informed investment decisions.
Therefore, MovieIQ aims to provide analytical insights to support these decisions. Its predictions should be treated as decision-support information rather than guaranteed financial outcomes.

3. The objective of project is to develop a predictive analytics solution that analyses movie performances based on movie-related data through selected performance indicators and predicts whether a movie is likely to be successful or unsuccessful based on as said above selected performance indicators and also identifying relationships and patterns associated with movie success.
Thus, 3 concrete steps I would take to reach it -
(1) Data Preparation
(2) Data Analysis
(3) Testing, modelling and dashboard development

4. Project has a classification problem because the objective is to assign each movie to one of two predefined categories rather than predict a continuous numerical value.
The two categories are:
- 1 – Successful movie
- 0 – Unsuccessful movie
The model's target variable will be the success column.
The target variable is created using the following rule:
```python
success = 1 if revenue > budget else 0
```
The Random Forest Classifier will learn patterns from selected input features and use them to predict whether a movie belongs to the successful or unsuccessful category.
This is specifically a binary classification problem because there are two possible output categories.

Stage 1 - Data Preparation
1. The cleaned MovieIQ dataset contains 2,000 rows and 8 columns.
The following numerical fields were analysed:
Budget
Revenue
Popularity
Runtime
Vote Average

Using Python's Pandas describe() function, the following statistical measures were calculated:
Mean
Standard deviation
Minimum
25th percentile
Median (50th percentile)
75th percentile
Maximum

Key Findings:
Average movie budget is approximately 101.92 million.
Average movie revenue is approximately 178.06 million.
Median movie revenue is approximately 148.49 million.
Average movie runtime is approximately 130 minutes.
Average audience vote is approximately 6.04.

Note -
The average revenue is higher than the median revenue, suggesting that some high-revenue movies may be influencing the average.
Revenue also shows greater variability than budget, indicating differences in financial performance across movies.
These statistical summaries provide an initial understanding of the dataset and establish a foundation for further exploratory data analysis.

Python Implementation: Refer to notebooks/01_MovieIQ_EDA.ipynb, Stage 1 Q1 – Numerical Summary Statistics.

2. The cleaned MovieIQ dataset was examined for missing values, zero values in budget and revenue, negative financial values and duplicate records.
Actual Data Quality Results:
- Missing values across all eight columns: 0.
- Zero budget values: 0.
- Zero revenue values: 0.
- Negative budget values: 0.
- Negative revenue values: 0.
- Exact duplicate   records: 0.  
Where, a zero budget or revenue may indicate unavailable, incomplete or incorrectly recorded financial information. Such values can distort financial analysis and the movie success classification. Thus, since the data quality checks identified no missing values, zero or negative financial values, or exact duplicate records, no additional removal or imputation was necessary for these conditions w.r.t this current project. In short, the cleaned dataset passed the specified data quality checks and was suitable for proceeding with the next project's analytical activities.                                                           

3. A new target variable named 'success' was created using the following condition:

Success (1): Revenue > Budget
Unsuccessful (0): Revenue <= Budget

Actual Results:
(a) Classification
(b) Movie Count
(c) Percentage

(a)
Successful (1)
(b)
1,614
(c)
80.7%

(a)
Unsuccessful (0)
(b)
386
(c)
19.3%

(a)
Total
(b)
2,000
(c)
100%

Note -
Approximately 80.7% of movies in the cleaned dataset are classified as successful, while 19.3% are classified as unsuccessful.
The dataset is imbalanced because successful movies significantly outnumber unsuccessful movies.
This imbalance will be considered during predictive modelling because a model could favour the majority class and produce misleading accuracy results.

Python Implementation: Refer to notebooks/01_MovieIQ_EDA.ipynb, check whether success column
already exists

4. The genres column was examined to understand the distribution of genre information across the 2,000 movie records.

Actual Genre Verification Results:

(a) Genre classification
(b) Movie count

(a)
Movies with no genres
(b)
181

(a)
Movies with one genre
(b)
1,819

(a)
Movies with multiple genres
(b)
0

(a)
Total movies
(b)
2,000

Processing Approach:
The genre column will be maintained in a consistent format so that genre information can be used for filtering, grouping and analysis.
The original genres column contained string representations of Python lists containing genre dictionaries.
So, to make genre information useful for analysis, Python's ast.literal_eval() function was used to interpret the stored values, and a custom function was created to extract individual genre names.
Thus, a new column named genre_names was created to store the extracted genre names as Python lists.
Where, Actual Genre Processing Results:

(a) Verification
(b) Movie Count

(a)
Valid genre records
(b)
1,819

(a)
Empty genre lists
(b)
181

(a)
Parsing errors
(b)
0

(a)
Total movies
(b)
2,000

Examples of extracted genres:
Romance, Drama, Comedy, Adventure, Action and Horror.

If multiple genres are present in future datasets, they can be separated into individual genre categories using appropriate string-splitting or transformation techniques.
Movies without genre information should be identified separately rather than assigned an assumed genre.

Therefore, the current dataset contains 1,819 movies with one recorded genre and 181 movies without genre information. No multiple-genre records were identified in the verification performed.
Genre extraction was successfully completed and validated. The original genre information was retained, while the extracted genre names were stored in a separate column for further analysis.
The genre information will be used for further exploratory analysis stage.

Python Implementation: Refer to notebooks/01_MovieIQ_EDA.ipynb, Function to extract the
number of genres per movie, and Stage 1 Q4 – Genre Correct codes Verification, Extraction.

Stage 2 - Exploratory Data Analysis
1. Here, required to investigate the relationship between movie production budgets and movie revenues using a scatter plot and correlation analysis.
So, first,
The Data Quality Findings were:

The analysis included 2,000 movies.

Missing budget values: 0
Missing revenue values: 0
Zero budget values: 0
Zero revenue values: 0
Negative budget values: 0
Negative revenue values: 0

All 2,000 records were retained for the analysis.

Second,
The Correlation Analysis:

Pearson Correlation: 0.7598
Spearman Correlation: 0.7977

Both results indicate a strong positive association between movie budgets and revenues.

Next, Visualization:

A Budget vs Revenue scatter plot was created using logarithmic scales on both axes to accommodate the wide range of financial values.
Where, chart saved at: assets/budget_vs_revenue_scatter.png

Hence, Key Findings:
Movies with higher production budgets generally tend to generate higher revenues.
Revenue shows greater variability than production budgets.
Some movies generate comparatively high revenue despite having lower production budgets.
Higher production investment does not guarantee higher revenue.

Therefore, positive correlation suggests that production budget is associated with revenue performance. However, budget alone cannot determine whether a movie will succeed. Other
additional factors such as genre, popularity, audience preferences and other market conditions should also be investigated.
As, revenue should not be treated as profit because marketing, distribution and other expenses are not included in the analysis.

As a result, the analysis identified a strong positive association between movie production budgets and revenues. Budget can be a useful predictive feature for movie success analysis, but it should be evaluated alongside other relevant features.

2. Here, needed to identify the frequency and distribution of different movie genres across the dataset.

So, the Dataset Overview:

Total movies analysed: 2,000.
Recognised genres: 9.
Movies with unknown genres: 181.

Genre Frequency:

| Genre | Movie Count |
|---|---:|
| Romance | 220 |
| Adventure | 207 |
| Science Fiction | 205 |
| Animation | 203 |
| Comedy | 202 |
| Horror | 199 |
| Drama | 197 |
| Thriller | 194 |
| Action | 192 |

Visualization:

A horizontal bar chart was created to compare the frequency of recognised movie genres.
And chart saved at: assets/genre_distribution.png

Key Findings:
Romance is the most frequently represented genre, with 220 movies.
Action is the least frequently represented recognised genre, with 192 movies.
The nine recognised genres have relatively balanced representation.
181 movies have unknown genre information, representing 9.05% of the dataset.

Thus, the dataset shows relatively balanced representation across the nine recognised genres.
However, genre frequency alone cannot determine which genre is commercially successful or generates higher revenue.
As, further analysis of genre-wise success rates and revenue performance is required.

Therefore, genre distribution provides an understanding of the composition of the movie dataset. This analysis establishes a foundation for investigating the relationship between movie genres and commercial success.

On other hand, secondly, as required to investigate the success rate of movies across different genres using the existing success classification.
Which movie genres tend to be most successful movies?, thus,

Genre-wise Success Results:

| Genre | Total Movies | Successful Movies | Success Rate |
|---|---:|---:|---:|
| Drama | 197 | 162 | 82.23% |
| Horror | 199 | 163 | 81.91% |
| Animation | 203 | 165 | 81.28% |
| Comedy | 202 | 164 | 81.19% |
| Thriller | 194 | 157 | 80.93% |
| Romance | 220 | 178 | 80.91% |
| Adventure | 207 | 166 | 80.19% |
| Action | 192 | 151 | 78.65% |
| Science Fiction | 205 | 161 | 78.54% |
Whereas, movies classified under Unknown genre were excluded from the recognised genre comparison. Where, they accounted for 181 movies, including 147 successful movies.

Where, Visualization:
A horizontal bar chart was created to compare the success rates of the nine recognised movie genres.
And chart saved at: assets/genre_success_rate.png

Key Findings:
Drama has the highest success rate at 82.23%.
Science Fiction has the lowest success rate at 78.54%.
The difference between the highest and lowest recognised genre success rates is approximately 3.69 percentage points.
And, all nine recognised genres demonstrate success rates above 78% in this dataset.

So, Drama has the highest historical success rate among the recognised genres. However, the differences between genre success rates are relatively small.
However, Genre alone may not sufficiently explain movie success. Other variables, including production budget, popularity, audience ratings and runtime, should also be investigated.

As a result, Genre-wise success analysis provides useful information about historical movie performance. However, reliable movie success prediction requires evaluating multiple relevant features rather than relying exclusively on movie genre.

3. Here, to examine how popularity, runtime and vote_average relate to movie success and identify which feature has the strongest association with successful movies.

So, firstly, the Dataset Verification

Total movies analysed: 2,000.

Missing values:

Popularity: 0
Runtime: 0
Vote Average: 0
Success: 0

Success classification:

Unsuccessful movies (0): 386
Successful movies (1): 1,614

Feature Comparison by Movie Success

(a) Feature
(b) Unsuccessful Mean
(c) Successful Mean

(a)
Popularity
(b)
47.40
(c)
50.73

(a)
Runtime
(b)
131.62
(c)
129.08

(a)
Vote Average
(b)
6.12
(c)
6.02

Correlation Analysis

(a) Feature
(b) Pearson Correlation
(c) Spearman Correlation

(a)
Popularity
(b)
0.0461
(c)
0.0457

(a)
Runtime
(b)
-0.0347
(c)
-0.0353

(a)
Vote Average
(b)
-0.0231
(c)
-0.0228

secondly, the Visualization
Three boxplots were created to compare the distributions of popularity, runtime and vote_average between successful and unsuccessful movies.

And charts saved at:
assets/popularity_vs_success.png
assets/runtime_vs_success.png
assets/vote_average_vs_success.png

Key Findings

Successful movies have slightly higher average popularity (50.73) compared with unsuccessful movies (47.40).
Successful movies have a slightly shorter average runtime (129.08 minutes) compared with unsuccessful movies (131.62 minutes).
Unsuccessful movies have a slightly higher average vote_average (6.12) compared with successful movies (6.02).

Popularity has the strongest association with movie success among the three investigated features.
All three features demonstrate very weak individual correlations with the success classification.

Whereas, popularity is the most associated feature among the three variables investigated. However, its Pearson correlation of 0.0461 indicates an extremely weak positive linear association.
Runtime and vote_average also demonstrate negligible individual associations with movie success.

The boxplots show substantial overlap between successful and unsuccessful movie distributions, supporting the observation that these features do not clearly separate the two classifications.

Therefore, popularity, runtime and vote_average should not independently determine movie success predictions.
Other variables and potential interactions between features should also be investigated.

As a result, among popularity, runtime and vote_average, popularity demonstrates the strongest association with movie success in this dataset. However, the association is extremely weak.
As, reliable movie success prediction requires evaluating multiple relevant features together rather than relying on any single variable.

4. Here, to examine relationships between numerical features using a correlation matrix and heatmap, need to identify strongly correlated feature pairs, and then assess potential modelling concerns.

(1) Strongly Correlated Features

The strongest correlation was observed between:

| Feature Pair | Correlation | Interpretation |
|---|---:|---|
| Budget vs Revenue | 0.760 | Strong positive correlation |

This indicates that higher-budget movies tend to be associated with higher revenue in the dataset.

(2) Relationship with Movie Success

(a) Feature
(b) Correlation with Success

(a)
Revenue
(b)
0.374

(a)
Popularity
(b)
0.046

(a)
Budget
(b)
-0.032

(a)
Runtime
(b)
-0.035

(a)
Vote Average
(b)
-0.023

Revenue demonstrates the strongest positive correlation with the success variable, while the other numerical features have negligible linear correlations.

(3) Modelling Concerns

Multicollinearity:

The correlation of 0.760 between budget and revenue indicates a relatively strong relationship. This may create multicollinearity concerns for linear models and make individual feature effects harder to interpret.

Random Forest is generally less sensitive to multicollinearity, although correlated features can influence feature-importance interpretation.

Potential Target Leakage:

Revenue has a positive correlation of 0.374 with success. Before predictive modelling, the definition of the success variable must be reviewed to determine whether revenue was used to construct the target.

If revenue directly contributes to the success definition, using it as a predictor could introduce target leakage.

Therefore, the correlation analysis identified budget and revenue as the strongest positively correlated numerical feature pair, with a correlation coefficient of 0.760.

Revenue also demonstrated a positive association with movie success (0.374).

These findings highlight the importance of checking multicollinearity and potential target leakage before developing the predictive model.

Correlation indicates association and does not establish causation.

Refer to the Visualization: assets/correlation_heatmap.png 

Stage 3 - Statistical Testing
1. To determine whether average movie popularity differs significantly between successful and unsuccessful movies -

(1) Hypothesis Formulation

Null Hypothesis (H₀):

There is no statistically significant difference in mean popularity between successful and unsuccessful movies.

Alternative Hypothesis (H₁):

There is a statistically significant difference in mean popularity between successful and unsuccessful movies.

(2) Descriptive Statistics

(a) Metric
(b) Successful Movies
(c) Unsuccessful Movies

(a)
Sample Size
(b)
1,614
(c)
386

(a)
Mean Popularity
(b)
50.7333
(c)
47.4041

(3) Statistical Test Results

Welch's Independent Samples T-Test was performed to compare the mean popularity of the two independent movie groups.

(a) Statistical Metric
(b) Result

(a)
T-statistic
(b)
2.0617

(a)
P-value
(b)
0.039682

(a)
Significance Level (α)
(b)
0.05

As a result, the obtained p-value (0.039682) is lower than the significance threshold of 0.05.
Therefore, the null hypothesis is rejected.
There is sufficient statistical evidence to conclude that mean popularity differs significantly between successful and unsuccessful movies.
Where, successful movies have a higher observed mean popularity (50.7333) compared with unsuccessful movies (47.4041).

Popularity may provide useful information when examining movie success. However, the observed difference in average popularity does not establish causation or guarantee predictive accuracy.

Further analysis is necessary to determine the practical importance of this relationship.

2. Here, objective is to determine whether movie genre is statistically associated with movie success using the Chi-Square Test of Independence.
So,
(1) Hypothesis Formulation

Null Hypothesis (H₀):

There is no statistically significant association between movie genre and movie success.

Alternative Hypothesis (H₁):

There is a statistically significant association between movie genre and movie success.

(2) Contingency Table

The contingency table compares movie genres against the two movie success categories.

(a) Genre
(b) Unsuccessful (0)
(c) Successful (1)

(a)
Action
(b)
41
(c)
151

(a)
Adventure
(b)
41
(c)
166

(a)
Animation
(b)
38
(c)
165

(a)
Comedy
(b)
38
(c)
164

(a)
Drama
(b)
35
(c)
162

(a)
Horror
(b)
36
(c)
163

(a)
Romance
(b)
42
(c)
178

(a)
Science Fiction
(b)
44
(c)
161

(a)
Thriller
(b)
37
(c)
157

(a)
Unknown
(b)
34
(c)
147

(a)
Total
(b)
386
(c)
1,614

(3) Chi-Square Test Results

(a) Statistical Metric
(b) Result

(a)
Chi-Square Statistic
(b)
1.7731

(a)
P-value
(b)
0.994569

(a)
Degrees of Freedom
(b)
9

(a)
Significance Level (α)
(b)
0.05

(4) Expected Frequency Validation

The minimum expected frequency was 34.93, and zero expected cells had frequencies below 5.
Therefore, the expected-frequency condition for the Chi-Square approximation was satisfied.

(5) Association Strength

Cramer's V was calculated to assess the strength of association.
Cramer's V = 0.0298
This indicates a negligible association between movie genre and movie success.

Therefore, obtained p-value of 0.994569 is greater than the significance threshold of 0.05.
Therefore, we fail to reject the null hypothesis.

There is insufficient statistical evidence to conclude that movie genre is associated with movie success in this dataset.

The very low Cramer's V value (0.0298) further indicates that the observed association is negligible.

Movie genre alone does not demonstrate a meaningful statistical association with movie success in this dataset.

Therefore, MovieIQ should not rely solely on genre when evaluating potential movie success. Other numerical and categorical features should also be investigated.

This result does not establish that genre has no predictive value under every modelling approach. Nonlinear relationships and interactions with other features may still exist.

Statistical method: Chi-Square Test of Independence.

Association strength measure: Cramer's V.

3. 
1) What Does a P-value Tell Us?

In simple terms, P-value helps us determine whether the observed result provides sufficient statistical evidence against the null hypothesis.

A smaller p-value indicates stronger evidence against the null hypothesis.

However, a p-value does not represent the probability that the null hypothesis is true, nor does it measure the practical importance of a result.

2) Significance Threshold Used

For both statistical tests in MovieIQ, a significance level of 0.05 (5%) was selected.

This means that the analysis uses a conventional 5% threshold for deciding whether the observed statistical evidence is sufficiently strong to reject the null hypothesis.

The decision rule was:

If p-value < 0.05: Reject the null hypothesis.

If p-value ≥ 0.05: Fail to reject the null hypothesis.

The 0.05 threshold is a widely used conventional significance level in statistical analysis. It provides a practical balance between controlling false-positive conclusions and identifying statistically significant findings.

3) Application to MovieIQ Statistical Tests

(a) Statistical Test
(b) P-value
(c) Significance Level
(d) Decision

(a)
Independent Samples T-Test
(b)
0.039682
(c)
0.05
(d)
Reject H₀

(a)
Chi-Square Test
(b)
0.994569
(c)
0.05
(d)
Fail to reject H₀

T-Test Interpretation:

The p-value of 0.039682 is below 0.05. Therefore, there is sufficient statistical evidence that mean popularity differs between successful and unsuccessful movies.

Chi-Square Test Interpretation:

The p-value of 0.994569 is above 0.05. Therefore, there is insufficient statistical evidence to establish an association between movie genre and movie success.

4) Overall Conclusion

The p-value helps MovieIQ evaluate whether observed relationships in the dataset provide sufficient statistical evidence against the null hypothesis.

Using a significance threshold of 0.05, the popularity comparison showed a statistically significant difference, whereas the genre association test did not show statistically significant evidence of an association.

These findings support evidence-based analysis rather than making conclusions based only on visual observations or assumptions.

However, statistical significance does not automatically establish causation or guarantee predictive performance.

Stage 4 - Predictive Modeling (Random Forest)
1. For predictive modelling, I selected Budget, Runtime and Genres as independent features (X), while Success was selected as the dependent target variable (y).

The Revenue column was excluded because it was directly used to calculate the success target. Including it would introduce target leakage and make the prediction unrealistic.

Popularity and Vote Average were excluded because they can contain post-release information that would not necessarily be available when a studio is planning its next movie. Title was excluded because it does not provide a meaningful numerical predictor in this baseline model.

Genre categories were converted into numerical features using One-Hot Encoding.

The final modelling dataset contained 12 independent features and one target variable.

2. I divided the dataset into 80% training data and 20% testing data using train_test_split from Scikit-learn.

The training dataset contained 1,600 records, while the testing dataset contained 400 records.

I used stratify=y to maintain approximately the same proportion of successful and unsuccessful movies in both datasets.

The random_state was set to 42 to ensure reproducibility.

A separate test dataset is important because it evaluates the model on records that were not used during training, providing a more realistic assessment of its predictive performance.

3. I trained a Random Forest Classifier using Scikit-learn with 300 decision trees.

Random Forest is an ensemble machine learning algorithm that combines predictions from multiple decision trees.

Each tree learns patterns from the training data. Their predictions are combined to determine the final classification.

For MovieIQ, the model uses budget, runtime and encoded movie genres to predict whether a movie will be successful (1) or unsuccessful (0).

I used class_weight='balanced' to account for the unequal distribution of successful and unsuccessful movies.

The trained model was saved using Joblib for future reuse.

4. The initial Random Forest model achieved an accuracy of 69.25%, precision of 81.45%, recall of 80.19% and F1-score of 80.81%.

The confusion matrix showed that the model correctly identified 18 unsuccessful movies and 259 successful movies.

However, it incorrectly classified 59 unsuccessful movies as successful and 64 successful movies as unsuccessful.

The model struggled particularly with identifying unsuccessful movies, achieving only 23% recall for this class.

The ROC-AUC score was 0.5101, indicating very weak discrimination between the two classes.

Furthermore, the majority-class baseline achieved 80.75% accuracy. Therefore, the initial Random Forest did not outperform the baseline in overall accuracy.

These results indicate that the current model has limited predictive reliability and requires further investigation and additional informative pre-release features.

5. The Random Forest feature importance analysis identified Budget as the most influential feature, contributing approximately 51.02% of the total importance score.

Runtime was the second most influential feature, contributing approximately 41.35%.

Together, budget and runtime accounted for approximately 92.37% of the model's total feature importance. Individual genre features contributed relatively little.

This broadly agrees with the EDA findings, where success rates across budget groups and runtime groups showed relatively modest differences.

The genre findings also align with the Stage 3 Chi-Square test, which did not provide sufficient statistical evidence of an association between movie genre and movie success.

However, feature importance represents the model's internal use of features and does not establish causation or guarantee predictive reliability.

Stage 5 - Streamlit Dashboard & Deployment

1. MovieIQ provides interactive filters through Streamlit's sidebar. Users can select a movie genre and set a minimum audience vote average. The selected filters dynamically update the movie dataset, key performance indicators, visualisations and movie analysis table. This allows users to explore different movie categories and their success patterns interactively.

2. MovieIQ integrates exploratory data analysis and statistical testing into its Streamlit dashboard. Eight visualisations help users understand movie performance patterns through different indicators inclusive charts.

The dashboard also presents Welch's Independent-Samples T-Test and Chi-Square Test results. The T-Test indicates a statistically significant difference in popularity between successful and unsuccessful movies, whereas the Chi-Square test does not establish a statistically significant association between genre and movie success at the 5% significance level.

3. MovieIQ includes an interactive movie prediction interface powered by the trained Random Forest Classifier.

Users can enter three types of movie characteristics:

Estimated production budget.

Expected movie runtime.

Selected movie genre.

The application converts the selected genre into the corresponding One-Hot Encoded model feature and prepares an input DataFrame using the exact feature names and structure used during model training.

The trained Random Forest model then generates a binary prediction:

Success (1): Movie predicted to be successful.

Unsuccessful (0): Movie predicted to be unsuccessful.

The application also displays the model-estimated success probability using a percentage metric and progress bar.

This probability represents the model's estimated output and should not be interpreted as a guarantee of actual commercial success.

4. A requirements.txt file was created to document the Python libraries required to run MovieIQ. The Streamlit application was tested locally using the command "streamlit run MovieIQ.py".

The application successfully loaded the processed dataset, trained Random Forest model and model metadata. Interactive filters, visualisations, statistical results and movie predictions were tested successfully.

5. MovieIQ was successfully deployed using Streamlit Community Cloud.

The GitHub repository contains the Streamlit application, processed dataset, trained Random Forest model, model metadata, requirements.txt and supporting project files.

MovieIQ.py serves as the main application entry point.

The deployment configuration was successfully used to load the required Python dependencies, dataset, trained Random Forest model and model metadata in the cloud environment.

The deployed application successfully displayed the MovieIQ dashboard, including the movie dataset overview and KPI metrics.

The application is publicly accessible through Streamlit Community Cloud.

Deployment Changes:

Connected the MovieIQ GitHub repository to Streamlit Community Cloud.

Selected the main branch and configured MovieIQ.py as the application entry point.

Configured the public application URL.

Used the updated requirements.txt to install the necessary Python dependencies.

Ensured that the processed dataset, reproducible Random Forest model and model metadata were available to the application.

Successfully deployed the application to Streamlit Community Cloud.

Verified the successful loading of the dataset, trained model and metadata through the application's success message.

GitHub Repository:
https://github.com/manish-workspace-portfolio/MovieIQ

Live Application URL:
https://movie-predictive-film-success.streamlit.app/

Deployment Status: Successfully deployed.

Deployment Platform: Streamlit Community Cloud.

REFLECTION:
MovieIQ can provide useful initial insights into potential movie success using historical movie data and machine learning predictions.

However, I would not consider its predictions completely reliable for making actual production or investment decisions. The initial Random Forest model demonstrated limited predictive discrimination, with an ROC-AUC score of 0.5101.

One limitation is that the dataset does not capture important real-world factors such as marketing expenditure, competition, distribution strategy and changing audience preferences.

With more time, I would incorporate additional pre-release movie information, evaluate alternative machine learning algorithms and improve the model's ability to distinguish successful and unsuccessful movies.

MovieIQ should therefore be considered a decision-support analytical tool rather than a guaranteed movie-success prediction system.
