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
    const image = formData.get('image') as File;

    if (!image) {
      return NextResponse.json({ error: 'Missing image file' }, { status: 400 });
    }

    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'stega-a-'));
    const ext = path.extname(image.name) || '.png';
    const imagePath = path.join(tempDir, `analyse${ext}`);

    await fs.writeFile(imagePath, Buffer.from(await image.arrayBuffer()));

    const cwd = process.cwd();
    const projectRoot = path.resolve(cwd, '..');
    const pyPath = path.join(projectRoot, '.venv', 'Scripts', 'python.exe');

    const args = [
      '-m', 'stegavault.cli.main',
      'analyze',
      '--file', imagePath,
      '--json',
    ];

    const ps = spawn(pyPath, args, { cwd: projectRoot });

    let stdout = '';
    let stderr = '';

    ps.stdout.on('data', (data) => stdout += data.toString());
    ps.stderr.on('data', (data) => stderr += data.toString());

    return new Promise<NextResponse>((resolve) => {
      ps.on('close', async (code) => {
        try {
          await fs.rm(tempDir, { recursive: true, force: true });
        } catch {
          // ignore cleanup errors
        }

        if (code !== 0) {
          resolve(NextResponse.json({ error: stderr || stdout || 'Analysis failed' }, { status: 500 }));
          return;
        }

        try {
          resolve(NextResponse.json(JSON.parse(stdout)));
        } catch (error: unknown) {
          resolve(NextResponse.json({ error: `Invalid analysis output: ${getErrorMessage(error)}` }, { status: 500 }));
        }
      });
    });
  } catch (err: unknown) {
    return NextResponse.json({ error: getErrorMessage(err) }, { status: 500 });
  }
}
