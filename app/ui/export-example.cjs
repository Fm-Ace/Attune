// Export the built example as one offline HTML file
const fs = require("node:fs");
const path = require("node:path");
const read = (file) => fs.readFileSync(path.join(__dirname, file), "utf8");
const html = read("index.html")
  .replace('id="root"', 'id="root" data-example')
  .replace("/* bundle */", () => read("dist/app.js"));
fs.writeFileSync(process.argv[2] || path.join(__dirname, "dist/Attune-Example.html"), html);
