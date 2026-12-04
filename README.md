# The Makeup of A Hit Song: Analyzing the Features That Impact a Song's Popularity

Max Peterson

## Introduction

In this project, I examined data extracted from Spotify containing track and artist information in order to gain an understanding of what features have the greatest impact on a song gaining mainstream popularity. The data comes from two different files: `music_tracks.csv` and `artists.csv`. The original `music_tracks.csv` contains 114,000 rows, each row representing a unique track, across 114 genres. The data was collected by Yamac Eren Ay from the Spotify Web API and condensed into the Spotify Dataset 1921-2020 on Kaggle. The columns in this dataframe are the following:

| Column Name | Description |
|---|---|
|`track_id`| Spotify’s unique identifier for the track |
| `artists`: | Name(s) of the artist(s). Multiple artists are separated by semicolons |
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
| `track_genre`|
 Genre of the track, as labeled by Spotify |

The original `artists.csv` contains 1,162,095 rows where each row represents a unique artist. This data also comes from the Spotify Dataset 1921-2020 created by Yamac Eren Ay. The columns in this dataframe are the following:

| Column Name | Description |
|---|---|
| `id`| Spotify's unique identifier for the artist|
| `name`| Name of the artist |
| `followers`| Total number of followers on Spotify |
| `popularity`| Artist-level popularity score from 0-100, which is distinct from track popularity |
| `genres`| List of genre tags associated with the artist, stored as a string |

Throughout this project, I investigate my research question: Which features extracted from these songs and artists have the greatest impact on making a song popular. This analysis considers different types of factors like the structure of a song (tempo, speechiness, etc) or the production of a song (acousticness, loudness, etc) or the artists themselves (number of followers, popularity).

After delving into my research question and finding a handful of features, I design a model that predicts whether a new song will be popular with mainstream audiences. This is important because there are often specific things that artists must do to create a piece of art that reaches a wide audience. If certain telling factors can be attributed with popularity, then artists will have a blueprint to create something that reaches the mainstream.

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning
Both the artists and music trackes dataframes must be cleaned before merging because as they currently stand, there is no key that they can merge on. Starting with the `music_tracks.csv`, we will begin cleaning.
1. There is a column called `Unnamed: 0` that just contains the index number. It isn't adding anything to the dataset so that column can be removed.
1. There are some track ids that appear more than one time because the song classifies as being under multiple genres. Additionally, some of these tracks have conflciting release dates and popularity scores. In order to fix this, we can drop duplicate rows and add a date conflict column that contains a boolean of whether or not that track id contains date confliction. To handle the data and popularity score confliction, we will take the max popularity for that sone and the earliest recorded release date.
1. The release date column contains dates in different formats. If we try to convert these dates to all have day/month/year, then this will skew the data because of assigning the same day/month to songs that don't have that data. Instead, we can convert this column to just have the year of release.
1. There is also an issue when the tempo is zero or NaN. When this occurs, some rows proceed to also have valence, speechiness, danceability, and time_signature of 0. This resembles a failure with the audio capturing tools Spotify has and this should be marked in the dataset with an `failed_audio` column containing booleans. Additionally, since the audio features likely failed in these rows, the data should be set to np.nan to avoid skewing the data with false zeros.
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

### Univariate Analysis

### Bivariate Analysis

### Multivariate Analysis


## Assessment of Missingness

## Hypothesis Testing

## Framing a Prediction Problem

## Baseline Model

## Final Model

## Fairness Analysis
