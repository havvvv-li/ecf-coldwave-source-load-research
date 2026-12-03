from pathlib import Path
p=Path("run.py")
s=p.read_text()
s=s.replace("def execute(expected,","""def result_files():
    return {str(p.relative_to(OUTPUT)):p for p in OUTPUT.rglob("*")
            if p.is_file() and p not in (OUTPUT/"COMPLETE.json",OUTPUT/"COMPLETE.tmp")}

def execute(expected,""")
s=s.replace('{str(p.relative_to(OUTPUT)) for p in OUTPUT.rglob("*") if p.is_file() and p!=OUTPUT/"COMPLETE.json"}','set(result_files())')
s=s.replace('{str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob("*") if p.is_file()}','{name:digest(p) for name,p in result_files().items()}')
p.write_text(s)
p=Path("regression.py")
s=p.read_text().replace('def test(root, x, y):','''def test_output_guard(root):
    prior=run.OUTPUT
    try:
        run.OUTPUT=root/"output"
        run.OUTPUT.mkdir()
        run.write(run.OUTPUT/"RUN_IDENTITY.json",{"synthetic":True})
        (run.OUTPUT/"COMPLETE.tmp").write_text("interrupted receipt")
        names=run.result_files()
        assert set(names)=={"RUN_IDENTITY.json"}
        run.write(run.OUTPUT/"COMPLETE.json",{n:run.digest(p) for n,p in names.items()})
        inputs=(None,)*10
        run.execute({"synthetic":True},*inputs)
        try:
            run.execute({"synthetic":False},*inputs)
        except ValueError:
            pass
        else:
            raise AssertionError("Unrecognized output root accepted")
    finally:
        run.OUTPUT=prior

def test(root, x, y):
    test_output_guard(root)''').replace('"batch wrong seed rejected","batch corruption rejected"','"batch wrong seed rejected","batch corruption rejected","final receipt and output identity guard"')
p.write_text(s)

