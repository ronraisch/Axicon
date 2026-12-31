# מה החוקר מוסר?

פתחו את [המחברת](exploration.ipynb) ואת [שני](inputs.py) [קובצי העזר](plots.py). להדגמה אינטראקטיבית הורידו את [Axicon-Handoff.html](Axicon-Handoff.html) ופתחו בדפדפן. הדף עובד מקומית, מייצא קובץ בחירות לקטלוג הדוגמה ואינו מבצע פריסה.

### הודעה לדוגמה לאייג׳נט

> הפוך את exploration.ipynb לשירות sam-demo. בחר את התוצאה עם מסכה אחת וציון, כמו בתא 6. המשקולות המאושרות הן sam_vit_b_01ec64.pth. בדוק עם truck.jpg בנקודה החיובית (120,130) ועם groceries.jpg בתיבה (50,40,300,200). הקואורדינטות הן ביחס לחלון RGB ברוחב 384 וגובה 256. שמור על שקילות למחקר. בחר צוות לאבה, S3 scenes, הראביט של צוות לאבה, OpenShift מרכזי, שתי ליבות ו־4 GiB, בדיקת תקינות בלבד, רפו נפרד ודשבורד מוגן. הצג את הדוח לפני פריסה.

החוקר נותן גישה לגרסת המחקר, למשקולות ולדוגמאות. כשאפשר לשחזר את התוצאה האייג׳נט יכול להפיק את הפלט הצפוי. אם אי אפשר, צריך לספק פלט שמור לכל קלט. אין להזין מפתחות או סיסמאות. הבחירה בין תא 5 לתא 6 מהותית כי הצרכן מצפה למסכה אחת. המספור מתחיל באפס וכולל Markdown.

**חשוב** במחברת משנים את גודל התמונה. השירות מצפה לקבל חלון פיקסלים שכבר נמצא ברזולוציה המוסכמת. חיתוך מתוך מקור גדול אינו שקול להקטנת כל התמונה. בדוגמאות הכנו מראש PNG בגודל הנדרש. אם צריך להקטין את המקור בזמן הריצה יש להוסיף זאת במפורש ולבדוק המרת קואורדינטות.

### שחזור בידי האייג׳נט

Use a trusted environment with Git LFS, Python 3.12, Axicon installed with the studio extra and the reviewed original SAM package installed. Set DATA to an absolute directory with the checkpoint and the two images from the SAM notebook examples. Use a new output directory for each run.

```sh
ROOT="$PWD"
axicon inspect examples/notebook
python benchmarks/tasks/reference.py "$DATA" masks "$ROOT/build/gold-sam"
axicon convert examples/notebook/exploration.ipynb "$DATA/sam_vit_b_01ec64.pth" build/sam --task segmentation --size 256 384 --cell 6 --name sam-demo --batch 1
cd build/sam
axicon commission --catalog "$ROOT/examples/organization/catalog.yaml" --answers "$ROOT/examples/organization/answers.yaml" --destination ../op-sam
cd ../op-sam
python render.py production example.invalid/demo:local
cd component
OMP_NUM_THREADS=2 axicon certify "$ROOT/build/gold-sam" --stage production --p95 120000
```

Run render in a disposable checkout. It writes the stage configuration into the build context. The production label above tests local replay only. [Observed CPU report](../../benchmarks/tasks/notebook.json) · [Deployment prerequisites](../../docs/operations.md)
