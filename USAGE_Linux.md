# 🐧 StegaVault Usage Guide for Linux

Welcome to the Linux user guide for StegaVault! This guide covers everything from installation via bash to mastering the Web, TUI, and CLI interfaces.

---

## 1. 🚀 Quick Start (Installation)

1. Open your terminal emulator (GNOME Terminal, Konsole, Alacritty, etc.).
2. Navigate to your cloned StegaVault folder.
3. Make the setup script executable and run it:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```
4. Activate the environment (you must do this every time you open a new terminal):
   ```bash
   source .venv/bin/activate
   ```
   *(Note: The setup script will automatically handle Rust dependencies to build high-performance extensions natively!)*

---

## 2. 🎮 Choosing Your Interface

StegaVault gives you three different ways to interact with the toolkit:

### 🌐 1. Full-Stack Web App (Next.js)
StegaVault features a beautiful, responsive, full-stack Next.js web application for embedding, extracting, and forensic analysis.
* **How to open:** Open your terminal, navigate to the `stegavault-app` directory, run `npm install` (first time only), then run `npm run dev`. Open `http://localhost:3000` in your browser.
* **What you can do:** Use the rich interface to interact directly with the Python StegaCore engine visually. Perform steganography, view live metrics, and run deep AI-driven forensic analysis.

### 🎛️ 2. Terminal User Interface (TUI)
A beautiful, mouse-supported dashboard right in your terminal. This is the fastest way to work on Linux.
* **How to open:** Type `stegavault tui` and press Enter.
* **What you can do:** 
  * Browse files in the left panel.
  * Press **[e]** to open the Embed Wizard and hide data.
  * Press **[x]** to open the Extract Wizard to recover data.
  * Press **[a]** to run Forensic Analysis and get a live AI report in the right panel.

### 💻 3. Command Line Interface (CLI)
For automation, bash scripting, or tiling-window-manager enthusiasts.
* **How to open:** Just type `stegavault [command]` in your activated terminal.

---

## 3. 🛠️ Command Line (CLI) Examples

Here is how to perform core tasks using the CLI on Linux:

### A. Checking "Storage Capacity"
Before hiding a file, check how much space a carrier image has.
```bash
stegavault capacity --carrier input_photo.png --method hill_cost --level medium
```
*Tip: You can add `--json` to output raw JSON if you are piping into `jq`.*

### B. Hiding a File (Embedding)
You want to hide a PDF (`secret.pdf`) inside a photo (`input_photo.png`).
```bash
stegavault embed --carrier input_photo.png --payload secret.pdf --method hill_cost --level high --output stego_image.png
```
*Note: The CLI will securely prompt you to type a password using standard STDIN masking.*

### C. Extracting a Hidden File
You want to recover data from `stego_image.png`.
```bash
stegavault extract --stego stego_image.png --output recovered_secret.pdf --method hill_cost
```

### D. Running an AI Forensic Analysis
Ask the AI to analyze an image for hidden data.
```bash
stegavault analyse --image stego_image.png
```

---

## 4. 🤖 Enabling Cloud AI (Optional)
If you don't use Ollama for local processing, you can easily use free Cloud AI APIs. Export the secret key to your shell profile:

**Using Groq (Fastest):**
```bash
export GROQ_API_KEY="gsk_your_key_here"
stegavault analyse --image stego_image.png
```

**Using Gemini:**
```bash
export GEMINI_API_KEY="AIza_your_key_here"
stegavault analyse --image stego_image.png
```

---

## 5. 💡 Important Stealth Tips
* **Avoid solid colors:** Hiding data in a photo of a clear blue sky is easy for computers to detect. Try to use "busy" photos (trees, cities, textures).
* **Compression destroys data:** Do not send your `stego_image.png` over WhatsApp, Signal, or Discord as a standard media image. They will compress the image and destroy your hidden data. Send it as an uncompressed "File/Document" attachment, or use `tar`/`zip` first.
* **Use HILL:** For maximum security against SRM analysis, always use `--method hill_cost`. It is statistically the hardest method to detect.
