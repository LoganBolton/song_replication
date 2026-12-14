from pathlib import Path

s = Path("template.html").read_text()
Path("Levels-Switch.html").write_text(
    s.replace("=DATA;", "=" + Path("data.json").read_text() + ";").replace(
        "=WAVE;", "=" + Path("wave.json").read_text() + ";"
    )
)
Path("test.js").write_text(
    s.split("<script>")[1]
    .split("</script>")[0]
    .replace("=DATA;", "=['YQ==','Yg=='];")
    .replace("=WAVE;", "=[[1],[1]];")
)
