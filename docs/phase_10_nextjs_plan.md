# Phase 10: Full-Stack StegaVault Web Migration

This plan outlines the steps to migrate the current "demo" Web UI into a professional **Full-Stack Next.js Application**. This migration will bridge the gap between the browser and the Python StegaCore engine, enabling all 16 methods to work in real-time.

## 🏗️ Core Architecture
The new architecture will use a **Next.js + Python Bridge** model.

| Layer | Technology | Responsibility |
| :--- | :--- | :--- |
| **Frontend** | **Next.js 15 (App Router)** | Premium UI, file handling, state management. |
| **Styling** | **Tailwind CSS + Lucide Icons** | Modern, animated "Glassmorphism" aesthetic. |
| **Backend API** | **Next.js Route Handlers** | API endpoints (`/api/embed`, `/api/extract`). |
| **Bridge** | **Python Subprocess / CLI** | Executes the `stegavault` core engine in the background. |

---

## 🚀 Implementation Roadmap

### 1. Project Initialization
- Initialize a new Next.js project in a dedicated `stegavault-app/` directory.
- Configure Tailwind CSS with the project's signature "Noir & Amber" color palette.
- Set up a basic layout with a sidebar for Navigation (Dashboard, Embed, Extract, Forensic, History).

### 2. The Command Bridge (Backend)
- Create Next.js API routes that handle `multipart/form-data` uploads.
- Implement a utility to call the local Python environment:
  ```typescript
  // Example Bridge Logic
  import { spawn } from 'child_process';
  
  export async function executeStegaVault(args: string[]) {
    return new Promise((resolve, reject) => {
      const ps = spawn('stegavault', args);
      // ... handle buffers and response ...
    });
  }
  ```
- Map the UI inputs (Method, Security Level, Password) directly to CLI flags.

### 3. Modernized Frontend components
- **Dynamic Dropzone**: Support for all media types (PNG, BMP, WAV, PDF, MP4).
- **Live Progress**: Use Server-Sent Events (SSE) or simple loading states to stream progress during heavy Rust-accelerated analysis.
- **AI Report Viewer**: Convert the raw JSON output from `stegavault analyze` into a beautiful, human-friendly markdown report.

### 4. Interactive "Methods" Catalog
- Port the current `methods` logic into a searchable React component.
- Add "Try Now" buttons to each card that pre-fills the Embed/Extract forms.

### 5. Local/Cloud Hybrid AI
- Integrate with the existing `.env` configuration to use:
  - Local **Ollama** (if available on the server).
  - Cloud **Groq/Gemini** APIs for instant forensic reports.

---

## 🎨 Design Vision
- **Aesthetic**: Premium dark mode, subtle motion-blur backgrounds, and glow effects on "Success" states.
- **Icons**: Use professional SVG icons (Lucide) for all actions.
- **UX**: Zero-refresh navigation using Next.js client-side routing.

---

## 📌 Next Steps
> [!IMPORTANT]
> To begin Phase 10, I will first need to create the Next.js project structure and install the necessary dependencies (`lucide-react`, `framer-motion`, etc.).

**Should I start by initializing the Next.js project structure for you?**
