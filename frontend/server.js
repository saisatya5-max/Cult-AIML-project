const express = require('express');
const path = require('path');
const app = express();
const PORT = process.env.PORT || 3000;

// Serve static files from the 'src' directory
app.use(express.static(path.join(__dirname, 'src')));

// Middleware for parsing JSON
app.use(express.json());

// Main entry point
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'src', 'index.html'));
});

// Start server
app.listen(PORT, () => {
  console.log(`===================================================`);
  console.log(`  NIFTY-50 Investment Intelligence Dashboard       `);
  console.log(`  Running locally at: http://localhost:${PORT}      `);
  console.log(`===================================================`);
});
