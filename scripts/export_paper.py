
import markdown
import os

def export_paper():
    input_file = "docs/paper.md"
    output_file = "docs/paper.html"
    
    # Read markdown
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Convert to HTML with some math support extensions if possible, or basic
    html_content = markdown.markdown(text, extensions=['extra', 'codehilite', 'toc'])
    
    # Add simple styling
    styled_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Adaptive RL Paper</title>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 800px; margin: 40px auto; line-height: 1.6; padding: 20px; }}
            h1, h2, h3 {{ color: #2c3e50; }}
            code {{ background-color: #f8f9fa; padding: 2px 4px; border-radius: 4px; }}
            pre {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; overflow-x: auto; }}
            img {{ max-width: 100%; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
            blockquote {{ border-left: 4px solid #ddd; padding-left: 15px; color: #666; }}
        </style>
        <script type="text/javascript" id="MathJax-script" async
          src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js">
        </script>
    </head>
    <body>
        {html_content}
        <script>
            window.onload = function() {{
                setTimeout(function() {{ window.print(); }}, 1000);
            }};
        </script>
    </body>
    </html>
    """
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(styled_html)
    
    print(f"✅ Successfully converted {input_file} to {output_file}")
    
if __name__ == '__main__':
    try:
        export_paper()
    except ImportError:
        print("❌ 'markdown' library not found. Installing...")
        os.system("pip install markdown")
        export_paper()
