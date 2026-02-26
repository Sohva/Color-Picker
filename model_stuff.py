import csv
import urllib
from os import path

import numpy as np
import requests
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, Flatten, Input, Concatenate
from PIL import Image
from bs4 import BeautifulSoup

_X = 12
_Y = 16
_IMAGE_DIR = "images"
_MOOD_FILE = "moods.csv"
cached_moods = {}

emotional = "emotional"
sad = "sad"
reflective = "reflective"
funny = "funny"
hopeful = "hopeful"
inspiring = "inspiring"
challenging = "challenging"
dark = "dark"
lighthearted = "lighthearted"
adventurous = "adventurous"
tense = "tense"
informative = "informative"
relaxing = "relaxing"
mysterious = "mysterious"


_DEFAULT_MOOD_VALUE = 0

all_moods = [emotional, sad, reflective, funny, hopeful, inspiring, challenging, dark, lighthearted,
             adventurous, tense, informative, relaxing, mysterious]

def get_cached_moods(cached_moods):
    id = "book-url"
    with open(_MOOD_FILE, 'r') as csvfile:
        csvreader = csv.DictReader(csvfile)
        for row in csvreader:
            cached_moods[row[id]] = row

def convert_mood_to_array(mood_dict):
    mood_array = np.zeros(len(all_moods))
    for i, mood in enumerate(all_moods):
        mood_array[i] = int(mood_dict[mood]) / 100
    return mood_array

def get_moods(URL, cached_moods):
    if URL in cached_moods:
        return convert_mood_to_array(cached_moods[URL])
    print("Mood cache miss for url ", URL)
    page = requests.get(URL + "/community_reviews")
    soup = BeautifulSoup(page.content, "html.parser")
    results = soup.find(class_="input_moods-list-reviews")
    mood_dict = {}
    if results:
        percentages = results.find_all("span", class_="percentage")
        moods = results.find_all("span", class_="md:mr-1")
        for i in range(len(moods)):
            mood_dict[moods[i].text] = int(percentages[i].text.replace("%", ""))
        for mood in all_moods:
            if mood not in mood_dict:
                mood_dict[mood] = 0
        mood_array = convert_mood_to_array(mood_dict)
        cache_moods(URL, mood_dict)
    else:
        mood_array = np.full(len(all_moods), _DEFAULT_MOOD_VALUE)
    return mood_array


def cache_moods(URL, mood_dict):
    print("Caching mood for url ", URL)
    id = "book-url"
    fieldnames = [id] + all_moods + ["series"]
    with open(_MOOD_FILE, 'a') as csvfile:
        csvwriter = csv.DictWriter(csvfile, fieldnames=fieldnames)
        print("Wrote %s" % URL)
        mood_dict[id] = URL
        csvwriter.writerow(mood_dict)


def url_to_img_name(url):
    book_id = url.split("/")[-1]
    return path.join(_IMAGE_DIR, book_id + ".jpg")


# Create a multi-input model
def create_model_with_moods(image_shape, additional_input_shape):
    # Image input
    image_input = Input(shape=image_shape)
    x = Flatten()(image_input)
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)

    # Additional data input
    additional_input = Input(shape=(additional_input_shape,))
    y = Dense(32, activation='relu')(additional_input)
    y = Dense(16, activation='relu')(y)

    # Concatenate
    combined = Concatenate()([x, y])

    # Final layers after combining
    z = Dense(32, activation='relu')(combined)
    z = Dense(16, activation='relu')(z)
    z = Dense(3, activation='sigmoid')(z)  # Output RGB values

    # Create the model
    model = Model(inputs=[image_input, additional_input], outputs=z)
    model.compile(optimizer='adam', loss='mean_squared_error')

    return model

def create_model(input_shape):
    model = Sequential()
    model.add(Flatten(input_shape= input_shape))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(3, activation='sigmoid'))  # Output 3 values for RGB
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def preprocess_image(image_path, img_size=(_X, _Y)):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(img_size)
    img = np.array(img) / 255.0  # Normalize pixel values to [0, 1]
    return img

def get_image_from_url(url, filename=None):
    if filename is not None and path.exists(filename):
        return True
    if filename is None:
        filename = path.join(_IMAGE_DIR, "temp.jpg")
    page = requests.get(url)
    soup = BeautifulSoup(page.content, "html.parser")
    print(soup)
    image_url = soup.find("div", class_="book-cover").find("img").get("src")
    if "placeholder-cover" in image_url:
        return False
    with urllib.request.urlopen(image_url) as url:
        with open(filename, 'wb') as f:
            f.write(url.read())
    return True

def create_training_data_random():
    train_images = np.random.rand(100, _X, _Y, 3)
    train_colors = np.random.rand(100, 3)
    return train_images, train_colors

def create_training_data_from_file(filenames, cached_moods):
    images = []
    colors = []
    moods = []
    max_length = 3900
    for filename in filenames:
        with open(filename, 'r') as csvfile:
            csvreader = csv.DictReader(csvfile)
            for row in csvreader:
                book_link = row["Book"]
                filepath = url_to_img_name(book_link)
                managed_to_get_image = get_image_from_url(book_link, filepath)
                if not managed_to_get_image:
                    print("Failed to get cover", book_link)
                    continue
                images.append(preprocess_image(filepath))
                colors.append(parse_rpg(row["Color"]))
                moods.append(get_moods(book_link, cached_moods))
                if len(images) > max_length:
                    break

    return np.array(images), np.array(moods), np.array(colors)

def parse_rpg(s):
    s = s.replace("rgb", "")
    s = s[1:-1].split(", ")
    return [int(x)/255 for x in s]

def show_color(predicted_color):
    from matplotlib import pyplot as plt
    plt.imshow([[predicted_color]], interpolation='nearest')
    plt.show()