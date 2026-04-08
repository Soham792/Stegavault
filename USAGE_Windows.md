# 🪟 StegaVault Usage Guide for Windows

Welcome to the Windows user guide for StegaVault! This guide covers everything from installation to mastering the Web, TUI, and CLI interfaces.

---

## 1. 🚀 Quick Start (Installation)

1. Open PowerShell or Command Prompt.
2. Navigate to your StegaVault folder.
3. Run the automated setup script:
   ```cmd
   setup_windows.bat
   ```
4. Activate the environment (you must do this every time you open a new terminal):
   ```cmd
   .venv\Scripts\activate
   ```
5. *(Optional)* For a **10x-100x speed boost**, install Rust from [rustup.rs](https://rustup.rs/), restart your terminal, and run the script again.

---

## 2. 🎮 Choosing Your Interface

StegaVault gives you three different ways to interact with the toolkit:

### 🌐 1. Full-Stack Web App (Next.js)
StegaVault features a beautiful, responsive, full-stack Next.js web application for embedding, extracting, and forensic analysis.
* **How to open:** Open your terminal, navigate to the `stegavault-app` directory, run `npm install` (first time only), then run `npm run dev`. Open `http://localhost:3000` in your browser.
* **What you can do:** Use the rich interface to interact directly with the Python StegaCore engine visually. Perform steganography, view live metrics, and run deep AI-driven forensic analysis.

### 🎛️ 2. Terminal User Interface (TUI)
A beautiful, mouse-supported dashboard right in your terminal. This is the fastest way to work.
* **How to open:** Type `stegavault tui` and press Enter.
* **What you can do:** 
  * Browse files in the left panel.
  * Press **[e]** to open the Embed Wizard and hide data.
  * Press **[x]** to open the Extract Wizard to recover data.
  * Press **[a]** to run Forensic Analysis and get a live AI report in the right panel.

### 💻 3. Command Line Interface (CLI)
For automation, scripting, or advanced users who prefer typing commands.
* **How to open:** Just type `stegavault` in your activated terminal.

---

## 3. 🛠️ Command Line (CLI) Examples

Here is how to perform core tasks using the CLI on Windows:

### A. Checking "Storage Capacity"
Before hiding a file, check how much space a carrier image has.
```cmd
stegavault capacity --carrier input_photo.png --method hill_cost --level medium
```

### B. Hiding a File (Embedding)
You want to hide a PDF (`secret.pdf`) inside a photo (`input_photo.png`).
```cmd
stegavault embed --carrier input_photo.png --payload secret.pdf --method hill_cost --level high --output stego_image.png
```
*Note: The CLI will securely prompt you to type a password (it will remain hidden).*

### C. Extracting a Hidden File
You want to recover data from `stego_image.png`.
```cmd
stegavault extract --stego stego_image.png --output recovered_secret.pdf --method hill_cost
```

### D. Running an AI Forensic Analysis
Ask the AI to analyze an image for hidden data.
```cmd
stegavault analyse --image stego_image.png
```

---

## 4. 🤖 Enabling Cloud AI (Optional)
If you don't have Ollama installed for local AI, you can easily use free Cloud AI completely within Windows CMD.

**Using Groq (Fastest):**
```cmd
set GROQ_API_KEY=gsk_your_key_here
stegavault analyse --image stego_image.png
```

**Using Gemini:**
```cmd
set GEMINI_API_KEY=AIza_your_key_here
stegavault analyse --image stego_image.png
```

---

## 5. 💡 Important Stealth Tips
* **Avoid solid colors:** Hiding data in a photo of a clear blue sky is easy for computers to detect. Try to use "busy" photos (trees, cities, textures).
* **Compression destroys data:** Do not send your `stego_image.png` over WhatsApp, Facebook, or Discord as a standard image. They will compress the image and destroy your hidden PDF. Send it as a "File/Document" attachment, or zip it first.
* **Use HILL:** For maximum security, always use `--method hill_cost`. It is statistically the hardest method to detect.
