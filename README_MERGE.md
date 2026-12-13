# دليل دمج برانش `mosab-new` مع `main` (Merge Guide)

هذا الملف يوضح الإضافات الموجودة في برانش `mosab-new` وكيفية دمجها بأمان مع برانش `main` بدون التأثير على إعدادات النشر (Vercel / APK) الموجودة على `main`.

---

## 1. ملخص الإضافات في برانش `mosab-new`

1. **تحديث نموذج الذكاء الاصطناعي (`AI Service` + `Backend` + `Flutter`):**
   - ربط توقع **المدة الزمنية** و**السعر (بعمولة 15%)** و**ترشيح الصنايعية** بملفات النشر الفعلية (`pricing.py`, `recommender.py`, `job_catalog.csv`, `models/duration_model.joblib`, `models/duration_model_report.json`, `models/tech_table.csv`).
   - حصر التشخيص والتسعير في **التخصصات الستة المتاحة في التطبيق** (`plumbing`, `electrical`, `carpentry`, `painting`, `ac_repair`, `cleaning`).
   - تبسيط شاشة الذكاء الاصطناعي ([lib/features/ai/ai_diagnosis_screen.dart](lib/features/ai/ai_diagnosis_screen.dart)) بإزالة حقل درجة الصعوبة ووصف المشكلة، والاعتماد على اختيار التخصص ونوع الشغلانة والمنطقة.
   - إصلاح مطابقة المواقع العربية (مثل `أسوان`، `إدفو`، `كوم أمبو`) في [backend/src/modules/ai/ai.service.ts](backend/src/modules/ai/ai.service.ts) لترشيح صنايعية المنطقة المطلوبة أولاً بناءً على التقييم والموقع.

2. **إضافة 148 صنايعي من محافظة أسوان في قاعدة البيانات:**
   - إضافة ملف [database/aswan_providers.json](database/aswan_providers.json) (148 صنايعياً في أسوان موزعين على التخصصات الستة).
   - تحديث [backend/src/config/bootstrap.ts](backend/src/config/bootstrap.ts) لعمل Sync تلقائي (Idempotent) لهؤلاء الصنايعية في PostgreSQL وRedis (`providers:geo` و`provider:work_area:{sr_id}`) عند تشغيل السيرفر.

3. **إصلاح ودعم البحث باللغة العربية بالكامل:**
   - إنشاء [lib/core/localization/search_helpers.dart](lib/core/localization/search_helpers.dart) واختباره عبر [test/arabic_search_helper_test.dart](test/arabic_search_helper_test.dart).
   - دعم البحث بالعربي بالـ `ال` أو بدونها (`السباك` / `سباك` / `السباكة` / `تلوين` / `تكييف`...)، والبحث بأسماء الصنايعية بالعربي (`محمود`, `أحمد`, `عمر`...)، والمدن والمحافظات (`أسوان`, `إدفو`, `كوم أمبو`, `البحيرة`...) في:
     - [lib/features/categories/categories_screen.dart](lib/features/categories/categories_screen.dart)
     - [lib/features/categories/category_technicians_screen.dart](lib/features/categories/category_technicians_screen.dart)
     - [lib/features/search/search_screen.dart](lib/features/search/search_screen.dart)
     - [lib/state/technician_search_controller.dart](lib/state/technician_search_controller.dart)
     - [backend/src/modules/catalog/catalog.routes.ts](backend/src/modules/catalog/catalog.routes.ts)
   - ترجمة المهن والمناطق في [lib/core/localization/app_localizations.dart](lib/core/localization/app_localizations.dart) ورفع حد التحميل في `fetchProviders` إلى 200 مزود.

4. **تطوير نظام التحقق OTP (عبر الإيميل Gmail SMTP أو واتساب):**
   - تحديث [backend/src/modules/auth/mailer.service.ts](backend/src/modules/auth/mailer.service.ts) لإرسال كود التحقق وإيميل تأكيد التفعيل عبر Gmail SMTP.
   - إضافة [backend/src/modules/auth/whatsapp.service.ts](backend/src/modules/auth/whatsapp.service.ts) لدعم الإرسال عبر Meta WhatsApp Cloud API أو Twilio أو Webhook مستقبلاً.
   - تحديث [backend/src/modules/auth/auth.service.ts](backend/src/modules/auth/auth.service.ts) للسماح بإعادة التسجيل لو الحساب ما زال `pending_verification` وإرجاع قناة الإرسال (`otp_channel` و`otp_destination`) إلى شاشة الـ OTP في Flutter ([lib/features/auth/otp_verification_screen.dart](lib/features/auth/otp_verification_screen.dart)).

---

## 2. الملفات التي لم يتم لمسها لتجنب التعارض مع `main`

تم الحفاظ على نسخة `main` الأصلية في ملفات النشر الخاصة بـ Vercel / APK حتى يكون الدمج سلساً بدون تراجع في إعدادات الإنتاج:
- `.github/workflows/build-apk.yml`
- `lib/core/network/api_config.dart`
- `backend/api/index.ts`
- `backend/src/app.ts`
- `backend/src/config/database.ts`
- `backend/src/middleware/error.middleware.ts`
- `lib/features/home/home_screen.dart`

---

## 3. طريقة الدمج (How to Merge `mosab-new` into `main`)

### الطريقة الأولى: عبر GitHub Pull Request (الأسهل)
1. افتح الريبو على GitHub: `https://github.com/mahmoudkallf198-ctrl/san3a-sohagy`
2. اضغط **Compare & pull request** من برانش `mosab-new` إلى `main`.
3. تأكد أن حالة الدمج تظهر **Able to merge** (أو راجع أي تعارضات بسيطة لو حصلت إضافات لاحقة على `main`).
4. اضغط **Merge pull request** ثم **Confirm merge**.

### الطريقة الثانية: عبر Git CLI من التيرمينال
```bash
# 1. جلب أحدث التغييرات من الريبو
git fetch origin

# 2. الانتقال إلى main وتحديثه
git checkout main
git pull origin main

# 3. دمج برانش mosab-new داخل main
git merge origin/mosab-new
```

**إذا ظهر تعارض (Merge Conflict) أثناء الدمج:**
- لو ظهر تعارض في ملفات `ai_service/` أو `backend/src/modules/ai/` أو `backend/src/modules/auth/` أو `lib/features/categories/`: احتفظ بنسخة `mosab-new`:
  ```bash
  git checkout --theirs <file_path>
  git add <file_path>
  ```
- لو ظهر تعارض في ملفات نشر Vercel (`backend/api/index.ts`, `lib/core/network/api_config.dart`, `.github/workflows/build-apk.yml`): احتفظ بنسخة `main`:
  ```bash
  git checkout --ours <file_path>
  git add <file_path>
  ```
- ثم أكمل الدمج وارفعه:
  ```bash
  git commit
  git push origin main
  ```

---

## 4. إعدادات البيئة المطلوبة بعد الدمج (`.env`)

تأكد من ضبط المتغيرات التالية في بيئة الباك إند (`backend/.env` محلياً أو Environment Variables على السيرفر/Vercel):

```env
# Email OTP via Gmail SMTP
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
SMTP_USER=your_gmail@gmail.com
SMTP_PASS=your_16_char_gmail_app_password
SMTP_FROM="San3a App <your_gmail@gmail.com>"

# Optional WhatsApp OTP (auto | meta | twilio | webhook | disabled)
WHATSAPP_PROVIDER=auto
WHATSAPP_SEND_CONFIRMATION=true
```

> **ملاحظة:** لا ترفع ملف `backend/.env` أبداً إلى Git (مضاف مسبقاً في `.gitignore`).

---

## 5. التحقق والاختبار بعد الدمج

شغّل الأوامر التالية بعد الدمج للتأكد من سلامة الباك إند والفرونت إند:

```bash
# 1. اختبار الباك إند
cd backend
npm install
npm run typecheck
npm run build
npm test

# 2. اختبار تطبيق Flutter
cd ..
flutter pub get
flutter analyze lib/ test/arabic_search_helper_test.dart
flutter test test/arabic_search_helper_test.dart
```
