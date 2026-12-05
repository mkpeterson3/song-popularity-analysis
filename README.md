# The Makeup of A Hit Song: Analyzing Music Features and Popularity

Max Peterson

## Introduction

In this project, I examined data extracted from Spotify containing track and artist information in order to gain an understanding of what features have the greatest impact on a song gaining mainstream popularity. The data comes from two different files: `music_tracks.csv` and `artists.csv`. 

The original `music_tracks.csv` contains 114,000 rows, each row representing a unique track, across 114 genres. The data was collected by Yamac Eren Ay from the Spotify Web API and condensed into the Spotify Dataset 1921-2020 on Kaggle. The columns in this dataframe are the following:

| Column Name | Description |
|---|---|
|`track_id`| Spotify’s unique identifier for the track |
| `artists` | Name(s) of the artist(s). Multiple artists are separated by semicolons |
| `album_name`| Name of the album |
| `track_name`| Name of the track |
| `popularity`| Spotify popularity score from 0–100, based on total plays and recency. Higher = more popular. |
| `duration_ms`| Duration of the track in milliseconds |
| `release_date`| Release date of the track — format varies: YYYY-MM-DD, YYYY-MM, or YYYY |
| `explicit`| Whether the track contains explicit content |
| `danceability`| How suitable the track is for dancing, based on tempo, rhythm stability, and beat strength (0–1) |
| `energy`| Perceptual intensity and activity: fast, loud, noisy tracks score high; classical scores low (0–1) |
| `key`| The musical key of the track (0 = C, 1 = C♯, …, 11 = B). -1 if no key was detected. |
| `loudness`| Overall loudness of the track in decibels (dB). Typically ranges from −60 to 0 dB. |
| `mode`| Whether the track is in a major (1) or minor (0) key |
| `speechiness`| Presence of spoken words: values above 0.66 are likely spoken word content; below 0.33 is music (0–1) |
| `acousticness`| Confidence that the track is acoustic rather than electronically produced (0–1) |
| `instrumentalness`| Probability that the track contains no vocals: values above 0.5 suggest instrumental content (0–1) |
| `liveness`| Probability that the track was recorded with a live audience (0–1) |
| `valence`| Musical positiveness: high values sound happy and cheerful; low values sound sad or angry (0–1) |
| `tempo`| Estimated beats per minute (BPM) |
| `time_signature`| Estimated number of beats per measure (typically 3 or 4) |
| `track_genre`| Genre of the track, as labeled by Spotify |

The original `artists.csv` contains 1,162,095 rows where each row represents a unique artist. This data also comes from the Spotify Dataset 1921-2020 created by Yamac Eren Ay. The columns in this dataframe are the following:

| Column Name | Description |
|---|---|
| `id`| Spotify's unique identifier for the artist|
| `name`| Name of the artist |
| `followers`| Total number of followers on Spotify |
| `popularity`| Artist-level popularity score from 0-100, which is distinct from track popularity |
| `genres`| List of genre tags associated with the artist, stored as a string |

Throughout this project, I investigated my research question: Which features extracted from these songs and artists have the greatest impact on making a song popular. This analysis considers different types of factors like the structure of a song (tempo, speechiness, etc), the production of a song (acousticness, loudness, etc), or the artists themselves (number of followers, popularity).

After delving into my research question and finding a handful of features, I designed a model that predicts whether a new song will be popular with mainstream audiences? This is important because there are often specific things that artists must do to create a piece of art that reaches a wide audience. If certain telling factors can be attributed with popularity, then artists will have a blueprint to create something that reaches the mainstream.

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning
Both the artists and music tracks dataframes must be cleaned before merging because as they currently stand, there is no key that they can merge on. Starting with the `music_tracks.csv`, we will begin cleaning.
1. There is a column called `Unnamed: 0` that just contains the index number. It isn't adding anything to the dataset so that column can be removed.
1. There are some track ids that appear more than one time because the song classifies as being under multiple genres. Additionally, some of these tracks have conflciting release dates and popularity scores. In order to fix this, we can drop duplicate rows and add a date conflict column that contains a boolean of whether or not that track id contains date confliction. To handle the data and popularity score confliction, we will take the max popularity for that song and the earliest recorded release date.
1. The release date column contains dates in different formats. If we try to convert these dates to all have day/month/year, then this will skew the data. Instead, we can convert this column to just have the year of release.
1. There is also an issue when the tempo is zero or NaN. When this occurs, some rows proceed to also have valence, speechiness, danceability, and time_signature of 0. This resembles a failure with the audio capturing tools Spotify has. Additionally, since the audio features likely failed in these rows, the data should be set to `np.nan` to avoid skewing the data with false zeros.
1. `artists` column contains artists separated by semicolons. Converting this into a list will make it easier for analysis.

`artists.csv` also needs some brief cleaning before merging the two.
1. There are 3 rows in the column `name` that contain missing values. This is because the name of these artists is the string 'None'. Therefore, we can clean this column by replacing these values with 'None'.
1. Some lists in the `genres` column are empty because they contain no tags. These empty lists should be filled with `np.nan` values for now until we find out the reason for their missingness.

Both dataframes are now ready to be merged together. The only information we want to keep in `artists.csv` is the columns `name` and `followers`. We want to merge on the artist name however the artists column in the music tracks dataframe has a list of artists. Therefore, we need to explode the music tracks dataframe and then merge with the two columns from the artists dataframe. We will then condense the merged dataframe to have one row for each track and there will be a column called `max_followers` that contains the maximum number of followers of the artist on the song if there is more than one artist. Additionally, we will create a column called `n_artists` that has an integer value representing the number of artists on a track.

The main dataframe has now been created and the columns that we will keep to determine which features have high impact on popularity are:
- artists
- duration_ms
- explicit
- danceability
- energy
- key
- loudness
- mode
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo
- time_signature
- track_genre
- popularity (will change later after univariate analysis)
- year_released
- max_followers
- n_artists
- artists

| track_id               | artists                         | album_name      | track_name                                         |   duration_ms | release_date   | explicit   |   danceability |   energy |   key |   loudness |   mode |   speechiness |   acousticness |   instrumentalness |   liveness |   valence |   tempo |   time_signature | track_genre        |   popularity | date_conflict   |   year_released | month_released   | day_released   | failed_audio   |
|:-----------------------|:--------------------------------|:----------------|:---------------------------------------------------|--------------:|:---------------|:-----------|---------------:|---------:|------:|-----------:|-------:|--------------:|---------------:|-------------------:|-----------:|----------:|--------:|-----------------:|:-------------------|-------------:|:----------------|----------------:|:-----------------|:---------------|:---------------|
| 0000vdREvCVMxbQTkS888c | ['Rill']                        | Lolly           | Lolly                                              |        160725 | 1963           | True       |          0.91  |    0.374 |     8 |     -9.844 |      0 |        0.199  |       0.0757   |            0.00301 |     0.154  |     0.432 | 104.042 |                4 | ['german']         |           44 | False           |            1963 | <NA>             | <NA>           | False          |
| 000CC8EParg64OmTxVnZ0p | ['Glee Cast']                   | Glee Love Songs | It's All Coming Back To Me Now (Glee Cast Version) |        322933 | 1970           | False      |          0.269 |    0.516 |     0 |     -7.361 |      1 |        0.0366 |       0.406    |            0       |     0.117  |     0.341 | 178.174 |                4 | ['club']           |           47 | False           |            1970 | <NA>             | <NA>           | False          |
| 000Iz0K615UepwSJ5z2RE5 | ['Paul Kalkbrenner', 'Pig&Dan'] | X               | Böxig Leise - Pig & Dan Remix                      |        515360 | 1983-02        | False      |          0.686 |    0.56  |     5 |    -13.264 |      0 |        0.0462 |       0.00114  |            0.181   |     0.111  |     0.108 | nan     |                4 | ['minimal-techno'] |           22 | False           |            1983 | 2                | <NA>           | False          |
| 000RDCYioLteXcutOjeweY | ['Jordan Sandhu']               | Teeje Week      | Teeje Week                                         |        190203 | 2018-02-12     | False      |          0.679 |    0.77  |     0 |     -3.537 |      1 |        0.19   |       0.0583   |            0       |     0.0825 |     0.839 | 161.721 |                4 | ['hip-hop']        |           62 | False           |            2018 | 2                | 12             | False          |
| 000qpdoc97IMTBvF8gwcpy | ['Paul Kalkbrenner']            | Zeit            | Tief                                               |        331240 | 2016-01-09     | False      |          0.519 |    0.431 |     6 |    -13.606 |      0 |        0.0291 |       0.000964 |            0.72    |     0.0916 |     0.234 | 129.971 |                4 | ['minimal-techno'] |           19 | False           |            2016 | 1                | 9              | False          |

### Univariate Analysis
I first want to explore the distribution of popularity in order to discover a good cutoff for defining whether a song is popular or not.

<iframe
  src="assets/popularity_hist.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

This plot shows the distribution of the songs in the dataset, illustrating how many songs never become popular at all with over eight thousand songs having a popularity score of 0. The ninetieth percentile of this distribution appears to be at a score of 60 so we will now use that as the cutoff. A new column called `is_popular` contains a boolean value stating whether or not a song meets this threshold.

### Bivariate Analysis
Next, I wanted to determine what genres to use and in order to do this, I only wanted to consider genres that had enough popular songs (above 20% of songs). I grouped the genre column into each individual genre and found the proportion of songs in that genre that were considered popular.

<iframe
  src="assets/genre_bar.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

This chart shows the number of genres that contain 20% or more popular songs and shows that pop songs tend to be the most popular at just above 60% while spanish tracks hover around the 20% likelihood to be popular.

Now only considering these genres, I wanted to look at two factors that I felt like would give me a variety of genres to work with: `energy` and `speechiness`. Energy considers the speed and loudness behind a track while speechiness looks at how much talking/singing is in the song comapared to instrumental elements. I used these two because they heavily differ in many genres. For example, there's a lot of speech in hip-hop but not a lot in chill music but both are still popular.

I then found the mean energy and speechiness by genre and ploted it on a graph to see what genres I could use.

<iframe
  src="assets/genre_scatter.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

From this plot, I wanted to consider genres with all different combinations of energy and speechiness. This led me my final choices of genre which were:
- Chill
- Pop
- Hip-hop
- Reggae
- Metal
- Electro
- Country
- Acoustic

The songs from this point on will only contain at least one of the genres above.

### Grouping and Aggregates
I then wanted to see if genre was a confounding factor by splitting danceability into three different categories: low, medium and high. I would then analyze the mean popularity score for tracks in each genre of each danceability category

| track_genre   |     Low Danceability |   Medium Danceability |    High Danceability |
|:--------------|--------:|---------:|--------:|
| acoustic      | 41.8008 |  43.3478 | 42.5686 |
| chill         | 52.6364 |  53.8952 | 54.1376 |
| country       | 15.5759 |  18.2968 | 19.2941 |
| electro       | 33.0969 |  38.0046 | 35.8244 |
| hip-hop       | 52.4783 |  48.8264 | 32.1416 |
| metal         | 43.7937 |  42.9801 | 52.4286 |
| pop           | 50.6201 |  42.6827 | 52.0031 |
| reggae        | 39.1905 |  22.2557 | 18.944  |

This plot demonstrates how genre is indeed a confounding factor. For example, hip-hop songs that have low danceability have a mean popularity score of 52.47 while country songs with low danceability have a mean score of 15.57. This illustrates how no two genres are the same and how the same characteristics in two different genres could have entirely different popularity.

## Assessment of Missingness

### NMAR Analysis
In the cleaned dataframe there are only two columns with missing data: `tempo` and `max_followers`.

With `tempo`, I don't believe any of the missing values are based on the values themselves. The tempo is likely missing due to a faulty reading within Spotify's audio analysis. It isn't likely that the value is missing because the track is too slow or fast.

Concerning max_followers, there are missing values within the main dataframe because when the artists and track datasets were merged, there were some tracks whose artist(s) weren't in the artist dataset. Therefore, this missingness depends on data assembly not the follower value itself. Therefore, `max_followers` cannot be NMAR.

I will explore the specific mechanism that is causing missingness for each column in the following section.

### Missingness Dependency
I will start by exploring the exact mechanism behind the missingness of `max_followers`. Each column needs to be checked to see if the missingness it dependent on it. Therefore, I will employ this structure when conducting my permutation tests:
- Null Hypothesis: The distribution of *X* is the same for tracks where `max_followers` is missing and tracks where it is not. Therefore, `max_followers` missingness is not dependent on *X*.
- Alternative Hypothesis: The distribution of *X* differs between tracks when `max_followers` is missing and when it's present. Therefore, the missingness of `max_followers` depends on *X* (MAR with respect to *X*)

After running these tests on each column, there were many columns that `max_followers` appeared to be dependent on one of which was `danceability`. Below is an empirical distribution of the observed statistic against the null hypothesis.

<iframe
  src="assets/emp_dist_dance.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

With such a low p-value, the null hypothesis can be rejected and `max_followers` is MAR dependent on `danceability`.

There were other columns that `max_followers` was not dependent on including `liveness`.

<iframe
  src="assets/emp_dist_live.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

Here, the p-value is near 1 which isn't statistically significant so we fail to reject the null hypothesis. This means that follower missingness is not dependent on the liveness column.

The same process can be repeated when trying to determine the missingness for tempo.

After performing the same testing, the missingness of `tempo` is also dependent on many columns including `energy`(p~0.001), but is not MCAR when conditioned on `danceability` (p~0.09).

## Hypothesis Testing
Now that missingness has been understood and genre has been determined a confounding factor, I want to unearth other meaningful features that may determine a song's popularity. I will first test danceability on this pair of hypotheses:

Null Hypothesis: Danceability has the same distribution for popular and non-popular tracks.

Alternative Hypothesis: Popular tracks are more danceable on average than non-popular tracks.

Test Statistic: Difference in means: `Mean danceability of popular songs` - `mean danceability of non-popular songs`

In order to generate an empirical distribution under the null, I used a permutation test with 10,000 simulations and shuffled the labels within each genre instead of the entire dataframe since genre was determined a confounding factor.

The plot below shows the results of the 10,000 simulations compared to the observed statistic.

<iframe
  src="assets/hyp_test_dance.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

The result yielded a p-value of around 0.0238 which means this test is statistically significant under the standard significance level of 0.5. This means that we can reject the null and popular songs tend to be more danceable on average than non-popular songs.

I also wanted to check the other music factors as well as `max_followes` to see which features were meaningful. My results were the following:

| Column Name | p_value | Meaning |
|---|---|---|
|explicit| 0.04| Popular more explicit|
|danceability| 0.0238| popular more danceable|
|duration_ms| 0.001| Popular songs are generally longer|
|energy| 0.7826| p-value not meaningful|
|loudness| 0.1132| p-value not meaningful|
|Speechiness| 0.179| p-value not meaningful|
|Acousticness| 0.162| p-value not meaningful|
|instramentalness| 0.9998| Popular less instramental|
|liveness|0.9754| Popular less liveness|
|tempo| 0.8594| p-value not meaningful|
|max_followers| 0.001 | Popular songs have more artist followers| 

## Framing a Prediction Problem
Thus far, we have gathered data to see what the most impactful features are on a songs popularity. Now, we will utilize these features in a binary classification model to predict whether or not a song will be popular (`is_popular`). The rest of the project will focus on answering this question:

Can we create a model that determines whether a song will be popular or not (using a popularity score cutoff of 60) using the following features:
1. Genre
1. Artist popularity
1. Danceability
1. Instramentalness
1. Duration

To evaluate this model, I will be using F1-score because a "popular" track is the minority in the dataset and F1 is a better metric to use when class imbalance is present.

## Baseline Model
My baseline model is a decision tree classifier with max depth 10 that predicts whether a track is popular using the column `is__popular`. To do this, it uses two feature:
1. `danceability` (quantitative): The hypothesis testing proved this to be a meaningful feature. Since this is already a numerical value between 0 and 1 it is left as is.
1. `track_genre` (nominal): Since each track could have several genres attributed to it, I used a multi-hot encoding that created a column with either 0 or 1 values for each genre (10 additional columns).

Therefore, there is 1 quantitative variable and 1 nominal variable. The preprocessing and baseline models are in the same pipeline which is trained on 80% of the data and tested on the other 20%.

The results of the baseline model are as follows:
- Accuracy Score: .7070
- Precision Score: 0.6498
- Recall Score: 0.2979
- F1 Score: 0.4084

These results leave lots of room for improvement. Around two-thirds of the test tracks were not popular meaning that a model that only predicts not popular would have an accuracy score of 0.67, which is only 4 points below this model. Also, the extremely low recall score shows that the model is missing a lot of popular songs and is likely being too safe when attributing "popular" to a song. F1 score is my main evaluation metric since popular songs are in the minority and 0.4084 is a low mark so there is lots of room for improvement.
## Final Model
This time using a random forest classifier with balanced class_weight built in a single Pipeline using the same training and testing data, I achieved slightly better results
My final model deployed the following features:
- `danceability` and multi-hot encoded `track_genre` from the baseline model.
- `max_followers` (ordinal): I decided to use the largest follower count from an artist on a track because artists with more followers are likely to gain more listeners upon release. More listeners equates to more exposure meaning a more likely chance to become popular. Missing values were filled with the median as states in the *Missingness Evaluation* section. This was also log transformed for readability since the counts are heavily right-skewed.
- `instrumentalness` (quantitative): These values range from 0 (song has vocals) to 1 (no vocals) so what's important is if a song is considered more instrumental or more vocal. We can attain that measurement by binarizing this column at 0.5.
- `duration_ms` (quantitative): The p-value in the hypothesis testing section shows how longer songs are generally more popular than not-popular songs.

I chose to incorporate a random forest because each genre has different audio features that make a song popular and a tree can understand these differences without needing a manual input. Additionally, employing multiple trees lowers variance while reducing overfitting which is necessary for testing data to perform well.

The hyperparameters I considered for this model were `n_estimators`, `max_depth`, and `min_samples_leaf`. I optimized these variables using **GridSearchCV** using the F1 Score for evaluation. The most optimal settings yielded:
- n_estimators = 300
- max_depth = None
- min_samples_leaf = 3

**Basline vs Final Model Performance on Same Testing Data**:

|Metric|Baseline|Final|
|---|---|---|
|Accuracy|0.71|0.78|
|Precision|0.65|0.68|
|Recall|0.30|0.69|
|F1|0.41|0.68|

The final model performed 7 points better on its accuracy score which is now 12 points better than a model that guesses "not-popular" for every song. F1 also increased 27 points mostly because recall shot up 39 points to 0.69 which means the model is now finding more popular songs. Precision actually slightly increased to 0.67 which is surprising given the expected tradeoff between precision and recall. This model is performs better both because of the increase in features and `class_weights=balanced` allowing popular songs to get higher weights during training.

## Fairness Analysis

To evaluate the fairness of my model, I will look at how the model performs for different amounts of followers.
- Low: Tracks with `max_followers` that is less than the follower median.
- High: Tracks with `max_followers` that is higher than the follower median.

To analyze these two groups, I will consider the following hypotheses, test statistic, and evaluation metric:
- Null Hypothesis: The model is fair and its precision for low and high-follower songs is roughly identical.
- Alternative Hypothesis: The model's precision is higher for hgih-follower songs than low-follower songs.
- Test statistic: Difference in precision scores of high and low follower counts.
- Evaluation Metric: We will look at the precision of the two groups because we want to see whether predicting popular is equally as reliable across both groups.

I performed this permutation test on 10000 trials and the p-value came out to be 0.3008. This value is not statistically significant so we fail to reject the null. Therefore, there is no apparent bias when it comes to model precision with artists of high and low follower counts.

I also want to examine precision scores across genre to see if the model predicted one genre better than the other. Below is a table of genre precision scores.

| genre    |   n_test |   n_pred_popular |   precision |\n|:---------|---------:|-----------------:|------------:|\n| acoustic |      195 |                2 |       0     |\n| chill    |      198 |               55 |       0.455 |\n| country  |      200 |                8 |       0.375 |\n| electro  |      189 |              107 |       0.738 |\n| hip-hop  |      204 |              103 |       0.689 |\n| metal    |      198 |              108 |       0.611 |\n| pop      |      199 |              151 |       0.841 |\n| reggae   |      217 |               21 |       0.667 |

It appears as though some genres like `acoustic` and `country` had lower precision scores while genres like `pop` and `electro` had significantly better precision scores. This is likely because pop songs made up a great portion of the total amount of popular songs so it's features may have been stronger than acoustic songs.