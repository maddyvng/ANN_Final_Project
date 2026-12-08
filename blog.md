# Online Shopper Purchase Prediction

## Introduction and Problem Statement
Online shopping accounts for a large share of modern commerce, yet the overwhelming majority of e-commerce sessions end without a purchase. Users browse product pages, compare options, hesitate, and leave. For e-commerce businesses, understanding what distinguishes a casual browser from a high-intent buyer is an important operational challenge: if a model can predict purchase likelihood from real-time browsing patterns, companies can tailor marketing strategies, personalize recommendations, and improve the shopping experience for targeted users, such as adding live chat prompts or incentives to checkout to encourage customers to make a purchase.

Building on previous e-commerce clickstream research by Sakar et al. (2019), this project investigates whether session-level browsing activity and metadata can accurately predict online purchasing decisions. We address two main research questions:

Behavioral Predictability: Which browsing metrics and session attributes correlate most strongly with completed online purchases?

Model Paradigm Comparison: How accurately do neural networks (supervised MLPs, unsupervised Autoencoders, and Tabular Transformers) predict online purchasing behavior compared to traditional machine learning algorithms (Logistic Regression and Gradient Boosted Decision Trees) on imbalanced tabular data?

Our working hypothesis is that neural networks can capture complex, non-linear behavioral patterns and outperform linear baseline ML models. At the same time, because structured tabular data is well-suited to tree-based models, we compare our neural architectures against XGBoost alongside Logistic Regression as a benchmark to test whether deep learning provides a measurable advantage over traditional ML techniques.

## Methodology & Data

### The data: 12,330 shopping trips, and most of them result in no-purchase.

Consider the last time you visited an online store without making a purchase. You may have browsed several products, reviewed the shipping information, become distracted, and eventually closed the browser tab. This interaction represents a single observation in our dataset.

We used the [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) from the UCI Machine Learning Repository, released under a CC BY 4.0 licence ([Sakar & Kastro, 2018](https://doi.org/10.24432/C5F88Q)). The dataset contains 12,330 visits to an online store, collected over a year. Each visit belongs to a different user.

Of those 12,330 visits, 10,422 ended without a purchase and 1,908 ended with one. That is roughly six browsers for every buyer.

What the data does *not* contain is product names, prices, customer identities, and demographics.

The 17 columns fall into three groups:

| Group | Columns | What it captures |
| --- | --- | --- |
| Page activity | Administrative, Informational, ProductRelated, and a matching duration for each | How many pages of each type the visitor opened, and how long they stayed |
| Google Analytics metrics | BounceRates, ExitRates, PageValues | Whether people tend to leave from the pages this visitor saw, and how valuable those pages usually are |
| Context | Month, SpecialDay, Weekend, VisitorType, OperatingSystems, Browser, Region, TrafficType | When the visit happened, how the visitor arrived, and what they arrived on |

The label we predict is `Revenue`, true if the visit ended in a transaction. There are no missing values anywhere, which saved us a lot of headache to preprocess this.

There is one column that stands out when we go through the data, **PageValues**. This variable represents a Google Analytics metric that estimates the average monetary value of a page based on its contribution to completed transactions. Its value is determined using information about whether a purchase was eventually made during the session. As a result, PageValues provides insight into the relationship between specific pages and purchasing behavior, but it should be interpreted with caution when predicting purchase intentions, as it gives the model a shortcut compared to pure browsing behavior.

### Our process: getting the data ready

We preprocess the data through `preprocess_data.py`, which generates one common output file used by all models. This approach was adopted deliberately to ensure consistency across the modelling process, which makes the comparison between models more reliable and easier to interpret.

#### Step 1: Remove the duplicates

The raw file contains 125 visits that are identical across all 18 columns. We cannot tell whether those are actually different people who happened to behave identically, or an artefact of how the site logged them. In either case, keeping these rows could cause problems. If identical rows end up in both the training and test sets, the model has already seen the same data during training. This could make the test results look better than they actually are and give us a misleading impression of how well the model performs on new data. Therefore, we remove them. 

```python
keep = ~pd.concat([X_df, pd.Series(y, name=TARGET)], axis=1).duplicated()
```


#### Step 2: Split the data

We divided the data into three sets: 70% for training, 15% for validation and 15% for testing. We used a fixed random seed to make sure that every model uses exactly the same data split, allowing for a fair comparison of their performance. The split is also *stratified* or balanced, meaning that each set maintains roughly the same proportion of buyers as the original dataset (15.6%). This ensures that the buyer-to-non-buyer ratio remains consistent across all three sets.

```python
idx_fit, idx_test = train_test_split(
    idx, test_size=test_size, stratify=y, random_state=random_state
)
idx_train, idx_val = train_test_split(
    idx_fit, test_size=val_fraction_of_fit,
    stratify=y[idx_fit], random_state=random_state,
)
```

#### Step 3: Fit the scaler on training data only

This is one of the most important steps in the preprocessing process. We calculate the averages and standard deviations used for scaling based on the **training set only**. We then use these same values to transform the validation and test sets:

```python
scaler = StandardScaler().fit(X_num.iloc[idx_train])
num_train = scaler.transform(X_num.iloc[idx_train])
num_val   = scaler.transform(X_num.iloc[idx_val])
num_test  = scaler.transform(X_num.iloc[idx_test])
```

As shown in the code, `.fit()` is used only once and only on the training data. This is important because the model should not have access to information from the validation or test sets during training. If we had scaled the entire dataset before splitting it, information from the test set would have influenced the training process. This can make the model  appear to perform better than it actually would on new, unseen data.

But why is scaling necessary in the first place?

The numerical variables in our dataset have very different ranges. For example, `ProductRelated_Duration` can reach several thousand seconds, while `BounceRates` typically ranges between 0 and 0.2. Without scaling, variables with larger values could have a greater influence on the model simply because of their size, rather than their actual importance. Scaling brings the numerical variables onto a comparable range, allowing the models to work with them more fairly.

#### Step 4: Encode the categories twice

The seven categorical columns, like `Month` and `TrafficType`, were one-hot encoded (where each category like month is turned into a checklist of simple Yes/No binary columns) for most of our models. Each category becomes its own yes/no column, and 10 numeric columns stay as 10 columns, and the 7 categorical columns expand into 63 binary colums for a total of 73.

```python
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoder.fit(X_cat.iloc[idx_train])
```

The setting `handle_unknown="ignore"` is important because it prevents errors when the model encounters a category in the test set that was not present in the training set. Instead of causing the code to crash, the encoder simply represents that category as a row of zeros.

We also created a second version of the same categorical columns, where each category is represented by an integer code. This is because the transformer uses these integer values to create its own representation of the categories, rather than receiving 73 separate binary columns. We will explain this approach in more detail later.

#### Step 5: Process the class imbalance

Only one visit in six ends in a purchase, so a model can score 84% accuracy by predicting "no purchase" every single time and learning nothing whatsoever. To stop that, every buyer in the training set counts about 5.4 times as heavily as every non-buyer when the model is penalised:

```python
pos_weight = n_neg / n_pos      # 5.4
```

This one number has a consequence we did not anticipate, which comes back in the Discussion.

### Five models

The goal was not simply to compare five different neural networks. Instead, we wanted to investigate a more specific question: **Does the added complexity of a neural network actually improve performance on a relatively small, tabular dataset like this one, which contains around 12,000 rows?**

To answer this, we included a range of models with different levels of complexity, starting with a simple baseline and gradually moving towards more advanced approaches. This allows us to see whether more complex models actually provide better results and whether the additional complexity is justified.

| Model | Description | Why we included it |
| --- | --- | --- |
| **Logistic regression** | Uses a weighted combination of the input features to predict the outcome | Serves as a simple baseline. If more complex models cannot outperform it, their added complexity may not be worthwhile. |
| **XGBoost** | Combines many small decision trees, where each new tree tries to correct the mistakes of the previous ones | A strong and widely used model for tabular data. It provides an important benchmark for the neural networks. |
| **MLP (64 → 32)** | A standard neural network with two hidden layers containing 64 and 32 neurons, respectively | Represents a straightforward neural network approach and allows us to compare our results with the original dataset paper. |
| **FT-Transformer** | Treats each feature similarly to a word and uses attention to learn relationships between them | Tests whether transformer architectures, which are widely used in language models, can also perform well on tabular data. |
| **Autoencoder** | Learns to reconstruct data from non-buyers and identifies observations that are difficult to reconstruct | Provides an unsupervised approach, allowing us to investigate whether buyers can be identified without training the model on buyer examples. |


#### What is an FT-Transformer?

Transformers are the architecture behind ChatGPT, and they work by treating a sentence as a sequence of words and letting every word "look at" every other word to work out what it means in context. The obvious question is whether that idea works when the data is a spreadsheet row instead of a sentence.

An FT-Transformer answers it by pretending each feature is a word. Every feature gets turned into its own short vector, a *token*, so one visit becomes a sequence of 18 of them:

```
[CLS] + 10 numeric tokens + 7 categorical tokens = 18 tokens
```

Numeric features get a learned per-feature projection, and categorical features get a custom lookup table where the model learns its own numerical 'profile' for each category, allowing it to discover on its own that certain months behave similarly.

```python
def forward(self, x_num, x_cat):
    # (B, n_numeric) -> (B, n_numeric, d_model)
    num_tokens = x_num.unsqueeze(-1) * self.num_weight + self.num_bias
    # (B, n_categorical) -> (B, n_categorical, d_model)
    cat_tokens = torch.stack(
        [emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embeddings)], dim=1
    )
    cls = self.cls.expand(x_num.shape[0], -1, -1)
    return torch.cat([cls, num_tokens, cat_tokens], dim=1)
```

The `[CLS]` token is added at the beginning of the sequence and does not contain any information initially. Its purpose is to collect information from all the other feature tokens as they pass through the attention layers. As the model processes the data, the `[CLS]` token gradually builds a representation of the entire visit. By the end, it acts as a summary of the input data, which the model then uses to make its final prediction:

```python
logits = self.head(x[:, 0]).squeeze(-1)   # read out the CLS token
```

The main difference compared to the MLP is how categorical features are represented. The MLP treats categories such as `Month_Nov` and `Month_Dec` as two separate and unrelated binary variables. In contrast, the transformer learns a small numerical representation (embedding) for each category. This allows the model to identify similarities between categories, such as November and December, based on the patterns in the data, without these relationships being defined in advance. The model has a total of 106,433 trainable parameters.

#### The autoencoder takes a different approach

The other four models are *supervised*, i.e. we show them visits, we show them whether each one ended in a purchase, and they learn the mapping. The autoencoder never sees a single buyer.

Instead it is trained **only on visits that ended without a purchase**, and its task is to squeeze each one through a narrow 12-number bottleneck and then rebuild it. The hope is that it gets very good at reconstructing ordinary non-buying visits and correspondingly bad at reconstructing buyers so a large reconstruction error (how badly the model makes mistakes when trying to rebuild a session from memory) becomes a buying signal.

It asks a different question: can you spot buyers by their strangeness alone? 

#### When to stop

All four neural models stop training the moment they stop improving on the validation set, and we keep the best version.

```python
if val_pr_auc > best_val_pr_auc:
    best_val_pr_auc = val_pr_auc
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0
else:
    wait += 1
    if wait >= PATIENCE:
        break
```


### Evaluation

#### Why accuracy is not 'accurate'

Here is a model we could have written in one line, with no neural network at all:

```python
def predict(visit):
    return "no purchase"
```

On this dataset it is right 84% of the time. It would look perfectly respectable in a results table and it is worth exactly nothing. So accuracy was not the most accurate evaluation here.

#### What is PR-AUC?

Our main evaluation metric is **PR-AUC (Precision–Recall Area Under the Curve)**. It measures how well a model identifies buyers by considering two important factors:

- **Precision**: Of all the visits the model predicted as likely purchases, how many actually resulted in a purchase? Low precision means the model incorrectly flags too many non-buyers as potential buyers.
- **Recall**: Of all the visits that actually resulted in a purchase, how many did the model successfully identify? Low recall means the model misses many potential buyers.

PR-AUC combines these two measures, allowing us to compare how well the different models identify buyers. It is particularly useful for our dataset because buyers make up only a relatively small proportion of all visits.

Precision and recall often involve a trade-off. A model can identify more potential buyers, but this may also mean incorrectly flagging more non-buyers. PR-AUC takes this into account by measuring the balance between precision and recall across different classification thresholds. This gives us a score that reflects how well the model performs across different levels of caution.

For our dataset, a model that makes predictions at random would achieve a PR-AUC of approximately 0.156, which corresponds to the proportion of buyers in the data. This serves as our baseline, meaning that models should perform better than this value to demonstrate that they are learning useful patterns.

We also report **ROC-AUC**, as it is a widely used evaluation metric that many readers may already be familiar with. However, ROC-AUC is generally less informative when working with imbalanced datasets, as it can make model performance appear better than it really is. For this reason, we include it for reference but rely on PR-AUC when comparing the models and making decisions.

#### Choosing the classification threshold

Each model produces a probability for every visit, indicating how likely it is that the visitor will make a purchase. We therefore need to choose a threshold that determines when a visit is classified as a likely purchase. The default threshold of 0.50 might seem like a natural choice, but it is not necessarily the best option for our dataset.

In our case, using 0.50 would lead to too many visits being classified as potential purchases. This is because we gave buyers 5.4 times more weight during training to account for the imbalance between buyers and non-buyers. As a result, the predicted probabilities are pushed upwards, making the default threshold less suitable.

Instead, we tested different thresholds and selected the one that gave the highest F1 score on the **validation set**. We then used this selected threshold when evaluating the model on the test set:

```python
grid = np.linspace(lo, hi, n)
return float(max(grid, key=lambda t: f1_score(y_true, (scores >= t).astype(int))))
```

The F1 score balances precision and recall, making it useful when choosing a threshold. Importantly, we only use the validation set for this selection. The test set remains separate and is used for the final evaluation.

The selected thresholds for our models ranged between 0.55 and 0.80, which is quite different from the default value of 0.50. This shows the importance of choosing a threshold by testing it.

#### How we evaluated the final models, using the test set only once

All decisions during model development, including the model architecture, learning rate, stopping point and classification threshold, were based on the validation set. The test set was kept separate and used only for the final evaluation, producing the results presented in the Results section.

This distinction is important because repeatedly checking performance on the test set could influence our decisions and lead us to adjust the models based on information they should not have access to. This would make the final results less reliable and give an overly optimistic picture of model performance.

To avoid this, we placed the entire process in a single script, `run_all.py`, which runs the full pipeline from beginning to end and recomputes all results from scratch. This also makes the process easier to reproduce and ensures consistency. In other words, every result reported in this post comes directly from running this script.



## Results
All five models were evaluated once on the held-out test set (1,831 sessions: 1,545 non-buyers and 286 buyers) using the classification thresholds selected on the validation set.

### Overall Model Comparison

XGBoost achieved the strongest overall performance across both PR-AUC (`0.765`) and ROC-AUC (`0.939`), outperforming the random no-skill baseline (`0.156`) by **4.9×**. Among the neural network architectures, the FT-Transformer (`0.749` PR-AUC) outperformed the standard MLP (`0.723` PR-AUC) and converged earlier (epoch 23 vs. epoch 34), while all four supervised models substantially outperformed the unsupervised Autoencoder (`0.300` PR-AUC).

| Model | PR-AUC | ROC-AUC | Improvement over baseline (0.156) |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **0.765** | **0.939** | **4.9×** |
| **FT-Transformer** | 0.749 | 0.934 | 4.8× |
| **MLP (64 → 32)** | 0.723 | 0.926 | 4.6× |
| **Logistic regression** | 0.672 | 0.910 | 4.3× |
| **Autoencoder** | 0.300 | 0.673 | 1.9× |

![Precision-recall curves](https://github.com/maddyvng/ANN_Final_Project/blob/main/blog_figures/pr_curves.png?raw=true)
*Figure 1: Precision–recall curves for all five models on the test set. The dashed line at 0.156 represents a random no-skill baseline. All four supervised models separate buyers cleanly across thresholds, whereas the unsupervised Autoencoder performs noticeably worse.*

![ROC curves](https://github.com/maddyvng/ANN_Final_Project/blob/main/blog_figures/roc_curves.png?raw=true)
*Figure 2: ROC curves for all five models on the test set. While ROC-AUC values exceed 0.91 for all supervised models, Precision–Recall curves provide a stricter view under the 84.4% / 15.6% class imbalance.*

![Confusion matrices](https://github.com/maddyvng/ANN_Final_Project/blob/main/blog_figures/confusion_matrices.png?raw=true)
*Figure 3: Test-set confusion matrices for all five models using their validation-tuned F1 thresholds. At its selected threshold, the Autoencoder flagged 620 of 1,831 sessions as purchases, of which only 159 were true buyers (precision ≈ 0.26).*

### Feature Importance & `PageValues` Ablation

Inspecting XGBoost's gain importance revealed that `PageValues` accounted for **0.272** of total feature importance—roughly 3.5× more than the next highest feature (`Month_Nov`). Across the dataset, `PageValues` is zero for **88.6%** of non-buyers compared to only **19.4%** of buyers.

![XGBoost feature importance](https://github.com/maddyvng/ANN_Final_Project/blob/main/blog_figures/xgb_feature_importance.png?raw=true)
*Figure 4: Top ten most important features in XGBoost measured by gain. `PageValues` dominates model splits (0.272), followed by seasonal indicators (`Month_Nov`, `Month_Mar`, `Month_May`) and page engagement metrics.*

To measure how heavily the models relied on `PageValues` versus pure browsing behavior, we retrained all four supervised models from scratch with `PageValues` removed (`python run_all.py --drop-page-values`). Every model lost roughly half of its PR-AUC, narrowing the gap between the best and worst supervised models from `0.093` to `0.029` and shifting the top rank from XGBoost (`0.353`) to the MLP (`0.357`).

| Model | PR-AUC with `PageValues` | Without `PageValues` | Performance decrease |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **0.765** | 0.353 | −54% |
| **FT-Transformer** | 0.749 | 0.346 | −54% |
| **MLP (64 → 32)** | 0.723 | **0.357** | −51% |
| **Logistic regression** | 0.672 | 0.328 | −51% |

![PageValues ablation](https://github.com/maddyvng/ANN_Final_Project/blob/main/blog_figures/pagevalues_ablation.png?raw=true)
*Figure 5: PR-AUC for the four supervised models with and without `PageValues`, compared against the 0.156 random baseline. Removing `PageValues` cuts PR-AUC by 51–54% across all architectures and compresses the performance spread between trees and neural networks.*


## Discussion

### The neural networks performed worse than the decision trees

We spent much of the project developing and testing neural networks. However, the best-performing model turned out to be XGBoost, which is based on decision trees. The results are summarised below:

| Model | PR-AUC | ROC-AUC | Improvement over baseline (0.156) |
| --- | --- | --- | --- |
| XGBoost | 0.765 | 0.939 | 4.9x |
| FT-Transformer | 0.749 | 0.934 | 4.8x |
| MLP | 0.723 | 0.926 | 4.6x |
| Logistic regression | 0.672 | 0.910 | 4.3x |
| Autoencoder | 0.300 | 0.673 | 1.9x |

![Precision–recall curves for all five models](/blog_figures/pr_curves.png)

*Figure: Precision–recall curves for all five models. The dashed line at 0.156 represents the baseline for a model that makes random predictions. The autoencoder performs noticeably worse than the other models.*

![ROC curves for all five models](/blog_figures/roc_curves.png)

*Figure: ROC curves for all five models. Although all models appear to perform relatively well, ROC-AUC can give an overly positive impression when working with imbalanced datasets.*


XGBoost achieved the best overall results. This is not particularly surprising, as decision tree-based models are often very effective when working with smaller tabular datasets. They can identify patterns by splitting the data according to feature values. For example, the model can learn whether `PageValues` is above zero or whether a visit took place in November. These types of relationships are common in tabular data and are relatively easy for decision trees to capture.

Neural networks, on the other hand, need to learn these relationships from the data themselves. With a relatively small dataset, this can be more difficult. Deep learning models are often particularly effective when working with data that has a more complex structure, such as images or sequences of text. Our dataset consists of individual rows of numerical and categorical values, which provides less opportunity for these models to take advantage of their architecture.

**One particularly interesting comparison is between the FT-Transformer and the MLP**, since both are neural networks trained using the same data and evaluation approach. The FT-Transformer achieved a PR-AUC of 0.749, compared to 0.723 for the MLP. It also reached its best performance earlier, at epoch 23 compared to epoch 34 for the MLP.

However, we should be careful when interpreting this difference. Both models were trained using only one random seed, meaning we cannot be certain how much of the performance difference comes from the model architecture and how much is due to random variation. Repeating the experiments with several random seeds would help determine whether the difference is consistent. This would be one of our priorities if we continued the project.

Our interpretation is that the difference is mainly related to how the two models handle categorical features. The MLP treats the different months as separate binary variables, meaning it has to learn their relationships independently. The transformer instead learns a numerical representation for each category, allowing it to identify similarities between months such as November and December. The fact that it also reached its best performance in fewer epochs supports the idea that this representation may be more suitable for the data.

It is also important to consider the additional resources required by the transformer. It contains 106,433 parameters and took approximately ten times longer to train than XGBoost, while still achieving a slightly lower PR-AUC. If we were choosing a model for practical use, XGBoost would therefore be the more sensible choice. The interesting finding is that the FT-Transformer came relatively close to XGBoost. The comparison also suggests that how categorical features are represented can have an important effect on neural network performance.

### One feature had a much larger influence than the others

One of the most important findings came from examining which features the XGBoost model relied on most heavily.

![XGBoost gain importance, top ten features](/blog_figures/xgb_feature_importance.png)

*Figure: Feature importance for the ten most important features in XGBoost, measured using gain. `PageValues` accounts for 0.272 of the total importance, approximately three and a half times more than the next most important feature.*

The results show that `PageValues` had a much greater influence on the model than any other feature. This raised an important question: was the model actually learning patterns in online shopping behavior, or was it relying mainly on this single column?

To investigate this, we removed `PageValues` and trained all models again from scratch.

| Model | PR-AUC with PageValues | Without PageValues | Performance decrease |
| --- | --- | --- | --- |
| XGBoost | 0.765 | 0.353 | -54% |
| FT-Transformer | 0.749 | 0.346 | -54% |
| MLP | 0.723 | 0.357 | -51% |
| Logistic regression | 0.672 | 0.328 | -51% |

![PR-AUC with and without the PageValues column](/blog_figures/pagevalues_ablation.png)

*Figure: PR-AUC for the four supervised models, with and without `PageValues`, compared against the baseline of 0.156. The results can be reproduced using `python run_all.py --drop-page-values`.*

The results show that all four models lost approximately half of their performance after removing `PageValues`. This leads to two important observations.

**First, the differences between the models become much smaller.** When `PageValues` is included, the difference between the best and worst-performing models is 0.093 PR-AUC. Without it, the difference is only 0.029. The ranking also changes completely, with the MLP becoming the best-performing model and XGBoost dropping to third place.

This suggests that much of the performance difference we originally observed between the models was related to how effectively they used this single feature, rather than their ability to identify more general patterns in shopping behavior. 

**Second, we need to consider whether `PageValues` is an appropriate feature to use in the first place.** As explained earlier, `PageValues` is a Google Analytics metric based on the average value of the pages visited during a session. The value is calculated using information about pages that were associated with completed purchases. This means the feature contains some information about what successful purchasing behavior looks like.

The difference between buyers and non-buyers is also quite clear. `PageValues` is zero for 88.6% of non-buyers, compared to only 19.4% of buyers.

This raises the question of whether using this feature gives the models an unfair advantage. After considering this, we concluded that it is not necessarily data leakage. The metric is calculated using historical website data rather than information from the specific visit being predicted. It is also available to an online retailer when making real-time predictions, which is the intended setting of the original dataset.

However, it is still not an entirely neutral feature. Since it is based on historical purchasing behavior, it already contains information that helps distinguish buyers from non-buyers. In this sense, the model is not learning everything from the visitor's browsing behavior alone.

Our conclusion is that both sets of results are worth reporting. **The PR-AUC of 0.765 represents the performance when `PageValues` is available**, as it would be in the intended practical setting. **A PR-AUC of approximately 0.35 represents what the models can achieve without this feature**, providing a better indication of how much they can learn from the remaining browsing behavior.

### Why the autoencoder performed poorly, and why we included it

The autoencoder achieved a PR-AUC of 0.300, compared to the baseline of 0.156. This means it performed better than random predictions, but considerably worse than the other models.

At its selected classification threshold, the autoencoder identified 620 out of 1,831 visits as potential purchases. However, only 159 of these were actual purchases, resulting in a precision of approximately 0.26. In practical terms, this means that around three out of four visits flagged by the model did not result in a purchase.

Interestingly, the basic idea behind the autoencoder did show some potential. Buyers had a higher average reconstruction error than non-buyers: 0.0406 compared to 0.0294. This means that the model had more difficulty reconstructing visits that resulted in purchases, which is what we expected.

However, the difference was not large enough to reliably distinguish individual buyers from non-buyers. Although the average reconstruction errors were different, the distributions overlapped considerably. As a result, the model struggled to identify individual visits correctly.

**The main problem was therefore the approach itself.** 
Anomaly detection works best when the observations we want to identify are unusual compared to the rest of the data. This is useful in applications such as fraud detection, equipment failures or unusual network activity.

However, a visit that results in a purchase is not necessarily unusual. Buyers and non-buyers may visit the same pages, use the same browsers and visit during the same months. The difference is more likely to come from combinations of features rather than one particularly unusual value. Since the autoencoder was trained to identify unusual observations, its approach was not particularly well suited to this problem.

There is also another limitation. The reconstruction error is influenced by which features are difficult for the model to reproduce, rather than necessarily by which features are most relevant for predicting purchases. Since our dataset contains 63 one-hot encoded categorical features and 10 numerical features, much of the reconstruction error may reflect differences in browser types and traffic sources. These differences are not necessarily useful for identifying buyers.

![Test-set confusion matrices for all five models](/blog_figures/confusion_matrices.png)

*Figure: Confusion matrices for all five models on the test set, using the classification thresholds selected on the validation set. The autoencoder's results show that it struggles to correctly identify buyers compared to the other models.*

We decided to keep the autoencoder in the project because its results are still informative. It shows that an unsupervised approach is not necessarily suitable for every classification problem. 

### Challenges and limitations

**The class imbalance affected our initial results.** Our first experiments produced high accuracy scores, but the models identified very few actual buyers. Giving more weight to the minority class improved this during training, but it also affected the predicted probabilities. Since buyers received 5.4 times more weight, the models tended to produce higher purchase probabilities. As a result, the standard classification threshold of 0.50 was no longer suitable.

After tuning the thresholds using the validation set, we obtained values between 0.55 and 0.80. Using the default threshold would have resulted in lower precision for all models. For example, XGBoost's precision for buyers decreased from 0.67 at its selected threshold to 0.55 at the default threshold of 0.50.

**We only used one random seed for our main comparison.** The comparison between the FT-Transformer and the MLP is based on one run for each model, with PR-AUC scores of 0.749 and 0.723, respectively. We therefore cannot determine whether the difference is mainly caused by the model architecture or by random variation.

Our pipeline supports experiments with multiple random seeds through the `--seeds` argument in `run_all.py`, which calculates the average performance and variation across runs. However, we did not carry out these additional experiments due to time constraints. 


## Conclusion

This project investigated whether neural networks outperform traditional machine learning models when predicting online purchasing intention across **12,205 deduplicated e-commerce sessions**. Across five modeling paradigms evaluated under strict validation-based tuning and severe class imbalance (`84.4%` non-buyers vs. `15.6%` buyers), we draw three main conclusions:

1. **Gradient Boosted Decision Trees remain the strongest practical choice:** XGBoost achieved the highest PR-AUC (`0.765`) and ROC-AUC (`0.939`) while training roughly ten times faster than the FT-Transformer. On structured tabular clickstream data of this scale, tree ensembles provide the best balance of predictive accuracy, interpretability, and computational efficiency.
2. **Feature representation matters for tabular neural networks:** Among neural architectures, the FT-Transformer (`0.749` PR-AUC) outperformed the one-hot encoded MLP (`0.723` PR-AUC), demonstrating that learned categorical embeddings and self-attention capture cross-feature relationships more effectively than sparse binary encodings—even though the added complexity did not surpass XGBoost.
3. **Supervised labels and historical page-value signals drive real-world performance:** Unsupervised anomaly detection via an Autoencoder (`0.300` PR-AUC) proved inadequate because buyers and non-buyers share overlapping browsing patterns. Meanwhile, our ablation study (that tested when we drop one feature, PageValues, and retrain everything from scratch to see how much the models depend on it) showed that `PageValues` accounts for roughly half of every supervised model's PR-AUC (`~0.75` down to `~0.35`), underscoring that while clickstream models can effectively target high-intent shoppers in production, much of their predictive power relies on historical page-conversion metrics rather than raw session duration alone.

## References

References
Alammar, J. (2018, June 27). The illustrated Transformer [Blog post]. https://jalammar.github.io/illustrated-transformer/

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. Advances in Neural Information Processing Systems, 34, 18932–18943. https://arxiv.org/abs/2106.11959

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? Advances in Neural Information Processing Systems, 35, 507–520. https://arxiv.org/abs/2207.08815

Sakar, C. O., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers’ purchasing intention using multilayer perceptron and LSTM recurrent neural networks. Neural Computing and Applications, 31(10), 6893–6908. https://doi.org/10.1007/s00521-018-3523-0

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30, 5998–6008. https://arxiv.org/abs/1706.03762