from model_stuff import *

if __name__ == "__main__":

    img_dataS = path.join("data", "Book Colour - S.csv")
    img_dataP = path.join("data", "Book Colour - P.csv")

    # Load the image and prepare data
    book_url = "https://app.thestorygraph.com/books/2e488770-68c7-4861-a8da-a1f3b7c5db28"
    get_image_from_url(book_url, filename=url_to_img_name(book_url))
    image_path = url_to_img_name(book_url)
    img = Image.open(image_path).convert('RGB')
    img.show()
    img = preprocess_image(image_path)
    input_shape = img.shape

    cached_moods = {}
    get_cached_moods(cached_moods)
    moods_input = get_moods(book_url, cached_moods)

    # Reshape the image for model input
    img_input = np.expand_dims(img, axis=0)
    print("input moods ", moods_input)
    moods_input = np.expand_dims(moods_input, axis=0)
    print("moods input ", moods_input)

    # Create and train the model
    model = create_model_with_moods(input_shape, len(all_moods))

    train_images, train_moods, train_colors = create_training_data_from_file([img_dataP, img_dataS], cached_moods)

    model.fit([train_images, train_moods], train_colors, epochs=10)

    def predict_color(input):
        # Predict the dominant color of the input image
        predicted_color = model.predict(input)[0]
        predicted_color = (predicted_color * 255).astype(int)  # Convert back to RGB values in [0, 255]
        print(f"Predicted dominant color (RGB): {predicted_color}")
        show_color(predicted_color)


    def construct_mood(*moods):
        moods_input = np.zeros(len(all_moods))
        for mood in moods:
            moods_input[all_moods.index(mood)] = 1
        moods_input = np.expand_dims(moods_input, axis=0)  # Add batch dimension
        return moods_input

    mood_attempts = [
        [sad, tense, mysterious, dark],
        [adventurous, funny, lighthearted],
        [relaxing, lighthearted, hopeful],
        [informative, challenging]
    ]

    predict_color([img_input, moods_input])

    for mood_attempt in mood_attempts:
        mood_vector = construct_mood(*mood_attempt)
        print(mood_attempt, mood_vector)
        predict_color([img_input, mood_vector])

