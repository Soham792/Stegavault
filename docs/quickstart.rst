Quickstart
==========

CLI Usage
---------
Embed a file:
``stegavault embed -c photo.png -p secret.pdf -m hill_cost --level high``

Extract a file:
``stegavault extract -s stego.png -o recovered.pdf -m hill_cost``

Analyse a file:
``stegavault analyze --file suspect.png``

Web UI
------
Navigate to ``stegavault-app/`` and run:

``npm install``
``npm run dev``

Open ``http://localhost:3000`` in your browser to access the full-stack interactive platform.
