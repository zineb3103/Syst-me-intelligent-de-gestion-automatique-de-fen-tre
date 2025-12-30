import runpy
import traceback

try:
    runpy.run_path('ml_prediction.py', run_name='__main__')
except Exception:
    tb = traceback.format_exc()
    print(tb)
    with open('ml_prediction_error.log', 'w', encoding='utf-8') as f:
        f.write(tb)
    raise
