const express = require('express');
const fs = require('fs').promises;
const path = require('path');
const app = express();
const port = 3000;

// Directory to save frames
const saveDir = process.env.FRAMES_DIR || path.join(__dirname, '..', '..', 'to_test');

// Ensure directory exists
async function ensureDir() {
  try {
    await fs.mkdir(saveDir, { recursive: true });
  } catch (err) {
    console.error(`Error creating directory: ${err.message}`);
  }
}

ensureDir();

// Middleware to parse JSON
app.use(express.json({ limit: '10mb' }));

// Endpoint to save frame
app.post('/save-frame', async (req, res) => {
  try {
    const { image } = req.body;
    if (!image) return res.status(400).json({ error: 'No image data provided' });

    // Extract base64 data (remove "data:image/png;base64," prefix)
    const base64Data = image.replace(/^data:image\/png;base64,/, '');
    // Generate unique filename with timestamp
    const filename = `frame_${Date.now()}.png`;
    const filePath = path.join(saveDir, filename);

    // Save image to file
    await fs.writeFile(filePath, base64Data, 'base64');
    res.json({ message: `Frame saved as ${filename}` });
  } catch (err) {
    console.error(`Error saving frame: ${err.message}`);
    res.status(500).json({ error: 'Failed to save frame' });
  }
});

// Serve the HTML file
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(port, () => {
  console.log(`Server running at http://localhost:${port}`);
});