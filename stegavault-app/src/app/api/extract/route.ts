import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs/promises';
import os from 'os';

const getErrorMessage = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

/**
 * Detect file type from magic bytes and return { ext, mime }.
 * Falls back to { ext: '.bin', mime: 'application/octet-stream' }.
 */
function detectFileType(buf: Buffer): { ext: string; mime: string } {
  if (buf.length >= 4) {
    // PDF: %PDF
    if (buf[0] === 0x25 && buf[1] === 0x50 && buf[2] === 0x44 && buf[3] === 0x46)
      return { ext: '.pdf', mime: 'application/pdf' };
    // PNG
    if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47)
      return { ext: '.png', mime: 'image/png' };
    // JPEG
    if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff)
      return { ext: '.jpg', mime: 'image/jpeg' };
    // GIF
    if (buf[0] === 0x47 && buf[1] === 0x49 && buf[2] === 0x46)
      return { ext: '.gif', mime: 'image/gif' };
    // BMP
    if (buf[0] === 0x42 && buf[1] === 0x4d)
      return { ext: '.bmp', mime: 'image/bmp' };
    // ZIP / DOCX / XLSX / PPTX (all ZIP-based)
    if (buf[0] === 0x50 && buf[1] === 0x4b && buf[2] === 0x03 && buf[3] === 0x04)
      return { ext: '.zip', mime: 'application/zip' };
    // RIFF container → WAV
    if (buf[0] === 0x52 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x46)
      return { ext: '.wav', mime: 'audio/wav' };
    // MP3 (ID3 tag)
    if (buf[0] === 0x49 && buf[1] === 0x44 && buf[2] === 0x33)
      return { ext: '.mp3', mime: 'audio/mpeg' };
    // MP4 (ftyp box at offset 4)
    if (buf.length >= 8 &&
        buf[4] === 0x66 && buf[5] === 0x74 && buf[6] === 0x79 && buf[7] === 0x70)
      return { ext: '.mp4', mime: 'video/mp4' };
    // TIFF (little-endian or big-endian)
    if ((buf[0] === 0x49 && buf[1] === 0x49 && buf[2] === 0x2a && buf[3] === 0x00) ||
        (buf[0] === 0x4d && buf[1] === 0x4d && buf[2] === 0x00 && buf[3] === 0x2a))
      return { ext: '.tiff', mime: 'image/tiff' };
  }
  // Plain text heuristic — sample first 512 bytes
  const sample = buf.slice(0, Math.min(512, buf.length));
  const isText = [...sample].every(
    b => (b >= 0x20 && b < 0x7f) || b === 0x09 || b === 0x0a || b === 0x0d
  );
  if (isText) return { ext: '.txt', mime: 'text/plain' };

  return { ext: '.bin', mime: 'application/octet-stream' };
}

export async function POST(req: NextRequest) {
  try {
    const formData = await req.formData();
    const stego = formData.get('stego') as File;
    const method = formData.get('method') as string;
    const level = formData.get('level') as string;
    const password = formData.get('password') as string;

    if (!stego || !method || !level) {
      return NextResponse.json({ error: 'Missing parameters' }, { status: 400 });
    }

    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'stega-x-'));
    const ext = path.extname(stego.name) || '.png';
    const stegoPath = path.join(tempDir, `stego${ext}`);
    const outputPath = path.join(tempDir, `extracted`);

    await fs.writeFile(stegoPath, Buffer.from(await stego.arrayBuffer()));

    const cwd = process.cwd();
    const projectRoot = path.resolve(cwd, '..');
    const pyPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');

    const args = [
      '-m', 'stegavault.cli.main',
      'extract',
      '--stego', stegoPath,
      '--method', method,
      '--level', level,
      '--output', outputPath,
      '--json',
      '--key', password ?? '',
    ];

    const ps = spawn(pyPath, args, { cwd: projectRoot });

    let stdout = '';
    let stderr = '';

    ps.stdout.on('data', (data) => stdout += data.toString());
    ps.stderr.on('data', (data) => stderr += data.toString());

    return new Promise<NextResponse>((resolve) => {
      ps.on('close', async (code) => {
        if (code !== 0) {
          await fs.rm(tempDir, { recursive: true, force: true });
          resolve(NextResponse.json({ error: stderr || stdout }, { status: 500 }));
          return;
        }

        try {
          const resultBuffer = await fs.readFile(outputPath);

          // Auto-detect the recovered file type from magic bytes
          const { ext: detectedExt, mime } = detectFileType(resultBuffer);
          const downloadName = `recovered_payload${detectedExt}`;

          const response = new NextResponse(resultBuffer, {
            status: 200,
            headers: {
              'Content-Type': mime,
              'Content-Disposition': `attachment; filename="${downloadName}"`,
              'X-Stega-Output': Buffer.from(stdout).toString('base64'),
              'X-Detected-Extension': detectedExt,
            }
          });

          await fs.rm(tempDir, { recursive: true, force: true });
          resolve(response);
        } catch (e: unknown) {
          await fs.rm(tempDir, { recursive: true, force: true });
          resolve(NextResponse.json({ error: 'Failed to read output: ' + getErrorMessage(e) }, { status: 500 }));
        }
      });
    });

  } catch (err: unknown) {
    return NextResponse.json({ error: getErrorMessage(err) }, { status: 500 });
  }
}
