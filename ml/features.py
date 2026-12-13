"""
Turns raw transaction rows into clean ML features. 
Both the trainer and scorer use this class so features always match.
"""

import numpy as np
import pandas as pd

class FeatureBuilder:
    '''
    Builds consistent ML features from raw transaction data.
    '''

    # list of feature columns that LightGBM model will use
    FEATURE_COLUMNS = [
        "amt",
        "hour",
        "day_of_week",
        "is_night",
        "city_pop",
        "age",
        "distance_km",
        "category_code",
        "gender_code"
    ]

    def __init__(self, category_map=None):
        '''
        Store an optional category name to number mapping.
        '''
        self.category_map = category_map

    def fit_transform(self, df):
        '''
        Learn category numbers from training data and return features.
        '''
        # find all unique categories and give each one a number
        categories = sorted(df["category"].dropna().unique())
        self.category_map = {cat: idx for idx, cat in enumerate(categories)}

        # build and return the feature table
        return self.transform(df)

    def transform(self, df):
        '''
        Turn raw transaction rows into the final feature columns.
        '''
        # work on a copy
        data = df.copy()

        # convert text dates into datetime objects
        trans_time = pd.to_datetime(data["trans_date_trans_time"])
        dob = pd.to_datetime(data["dob"])

        # extract time features from transaction timestamp
        data["hour"] = trans_time.dt.hour
        data["day_of_week"] = trans_time.dt.dayofweek
        data["is_night"] = ((data["hour"] < 6) | (data["hour"] > 22)).astype(int)

        # calculate the cardholder age in years
        data["age"] = ((trans_time - dob).dt.days / 365.35).clip(lower=18, upper=100)

        # calculate the distance between cardholder and merchant in kilometers
        data["distance_km"] = self._haversine_km(
            data["lat"],
            data["long"],
            data["merch_lat"],
            data["merch_long"]
        )

        # convert category text into numbers using our saved map
        # unknown categories get -1
        data["category_code"] = data["category"].map(self.category_map).fillna(-1).astype(int)

        # convert gender text into 1 for Male and 0 for Female
        data["gender_code"] = (data["gender"] == "M").astype(int)

        # return only the model feature columns
        return data[self.FEATURE_COLUMNS]

    def _haversine_km(self, lat1, lon1, lat2, lon2):
        '''
        Calculate distance in kilometers between two map coordinates.
        '''
        # convert degrees to radians for math calculation
        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)
        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)

        # find the difference in latitude and longitude
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        # apply haversine formula to get Earth surface distance
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(a))

        # earth radius is 6371 kilometers
        return 6371.0 * c