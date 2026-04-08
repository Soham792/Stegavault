# 🚀 Getting Started with StegaVault

Welcome to **StegaVault**! Whether you are a privacy enthusiast, a journalist, or just curious about hidden data, this guide will show you how to use the toolkit like a pro—without needing a PhD in computer science.

---

## 🧐 What is StegaVault?

Think of StegaVault as a **digital invisible ink machine**. 

Most tools just "hide" a file by sticking it at the end of an image. StegaVault is different. It "weaves" your data into the actual pixels of an image or the waves of an audio file using advanced math. This makes your hidden data almost impossible to "see" for both humans and specialized detection software.

### 🌟 Why is it better than other tools?

| Feature | Old Tools (Steghide, etc.) | StegaVault |
|---------|---------------------------|------------|
| **Security** | Easy to detect with modern tools | Uses "HILL" technology (state-of-the-art) |
| **Encryption** | Often none or very weak | **Military-grade (AES-256)** + Password protection |
| **Smart Hiding** | Hides data everywhere (easy to spot) | Finds "busy" areas (textures/edges) to hide data |
| **AI Analysis** | None | Includes an **AI Forensics Expert** to explain results |
| **Modern UI** | Command line only | Beautiful **Dashboard (TUI)** and **Web App** |

---

## 🛠️ Basic Usage (The "How-To")

### 1. Hiding a File (Embedding)
You want to hide a travel document (`secret.pdf`) inside a photo of a cat (`cat.png`).

**Via Dashboard (Easiest):**
1. Run the dashboard: `stegavault tui`
2. Select your `cat.png` in the list.
3. Press **[e]** for Embed.
4. Type the path to your secret file and a password.
5. Click **Embed**. Done!

**Via Command Line:**
```batch
stegavault embed --carrier cat.png --payload secret.pdf --method hill_cost --level high
```

---

### 2. Getting Your File Back (Extracting)
You received a photo and you know there is a file inside.

**Via Dashboard:**
1. Select the stego image.
2. Press **[x]** for Extract.
3. Enter the password used during hiding.
4. Your file is back!

**Via Command Line:**
```batch
stegavault extract --stego stego_cat.png --output recovered.pdf --method hill_cost
```

---

### 3. Checking "Storage Space" (Capacity)
Not every image can hold the same amount of data. A very "busy" photo (like a forest) can hold way more than a photo of a blue sky.

```batch
stegavault capacity --carrier photo.png --method hill_cost
```
*The tool will tell you exactly how many bytes you can safely hide.*

---

## 🔍 Forensic Analysis (The "Detective" Mode)
StegaVault isn't just for hiding; it's also for **detecting**. If you have a suspicious image and think someone is hiding data in it, use the **Analyse** feature.

1. Press **[a]** in the Dashboard.
2. The tool runs 5+ different mathematical "stress tests" on the pixels.
3. **The coolest part:** It then calls its built-in **AI Engine** to write a report for you, explaining in plain English why the image looks suspicious or clean.

---

## 💡 Pro-Tips for Maximum Stealth

1.  **Use "Texture" Images**: Avoid photos with large blocks of single colors (like a white wall or clear sky). Use photos with grass, trees, or cityscapes. They provide better "camouflage."
2.  **Use the "HILL" Method**: If you aren't in a rush, always use `--method hill_cost`. It is the most secure way to hide data currently known to researchers.
3.  **The "Quality" Level**:
    *   **Low**: Fits a lot of data, but a computer might notice something is wrong.
    *   **High**: Fits less data, but is virtually "invisible" even to forensic investigators.

---

## 🚦 Common Questions

**Q: Will the image look different after I hide something?**
A: To the human eye? No. Even under a microscope, the changes are so subtle that they look like natural camera "noise."

**Q: Can I send the hidden image on WhatsApp or Facebook?**
A: **Be careful!** Social media sites often "squish" (compress) images to save space. This "squishing" destroys the hidden data. It is best to send these images as "Files" or via Email/Cloud storage to keep them perfectly intact.

**Q: Do I need internet?**
A: **No.** Everything in StegaVault is designed to work 100% offline for your privacy. Even the AI can run locally if you have Ollama installed.

---
*Ready to start? Run `stegavault --help` to see more!*
