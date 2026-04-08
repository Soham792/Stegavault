import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs/promises';
import os from 'os';

const getErrorMessage = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

export async function POST(req: NextRequest) {
  try {
    const formData = await req.formData();
    const carrier = formData.get('carrier') as File;
    const payload = formData.get('payload') as File;
    const method = formData.get('method') as string;
    const level = formData.get('level') as string;
    const password = formData.get('password') as string;

    if (!carrier || !payload || !method || !level) {
      return NextResponse.json({ error: 'Missing parameters' }, { status: 400 });
    }

    // Write uploaded files to temp directory
    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'stega-'));
    // Preserve original carrier extension
    const ext = path.extname(carrier.name) || '.png';
    const carrierPath = path.join(tempDir, `carrier${ext}`);
    const payloadPath = path.join(tempDir, `payload`);
    const outputPath = path.join(tempDir, `stego${ext}`);
    
    await fs.writeFile(carrierPath, Buffer.from(await carrier.arrayBuffer()));
    await fs.writeFile(payloadPath, Buffer.from(await payload.arrayBuffer()));

    // Construct python CLI arguments
    // We assume `stegavault` is in PATH via the activated virtualenv,
    // but Next.js runs in its own process.
    // Instead of raw `stegavault`, let's run `python -m stegavault.cli.main`
    // using the absolute path to the venv python if possible.
    
    // Use the venv python with -m module mode so that the project root is
    // automatically added to sys.path (same as running `python -m stegavault`).
    // Running `python path/to/main.py` as a file does NOT add projectRoot to
    // sys.path, causing ModuleNotFoundError for the stegavault package.
    const cwd = process.cwd(); // CWD is stegavault-app
    const projectRoot = path.resolve(cwd, '..');
    const pyPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');

    const args = [
      '-m', 'stegavault.cli.main',
      'embed',
      '--carrier', carrierPath,
      '--payload', payloadPath,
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
          // Cleanup
          await fs.rm(tempDir, { recursive: true, force: true });
          resolve(NextResponse.json({ error: stderr || stdout }, { status: 500 }));
          return;
        }

        try {
          const resultBuffer = await fs.readFile(outputPath);
          
          const response = new NextResponse(resultBuffer, {
            status: 200,
            headers: {
              'Content-Type': 'application/octet-stream',
              'Content-Disposition': `attachment; filename="stego${ext}"`,
              'X-Stega-Output': Buffer.from(stdout).toString('base64'), // Send logs in header
            }
          });

          // Cleanup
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
