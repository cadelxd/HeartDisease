# Steps To Run
1. git clone https://github.com/cadelxd/HeartDisease.git
2. open terminal (cmd NOT powershell)
3. venv\Scripts\activate
4. pip install -r req.txt
5. python train_all_models.py (not required since trained model already uploaded).
6. python manage.py runserver

# What To Do Next
1. create frontend (use chatgpt for basic layout, ask claude to make it better).
2. right now we only have manual input, add upload medical record pdf function to make the UI more seemless. use gemini api for pdf parsing, ask to return the prompt in json format and leave the missing fields empty since its already being taken care of in the pipeline. dont call the api directly, use a .env file to store the api key and load it in the required file.<br> <b>ADD .env INTO .gitignore BEFORE PUSHING OTHERWISE YOUR API KEY WILL BE PUBLIC</b>

# How To Upload Changes
1. git pull origin main (IMPORTANT)
1. git add .
2. git commit -m "your message"
3. git push origin main