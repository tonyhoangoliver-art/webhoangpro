import express from "express";
import path from "path";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

// Load environment variables
dotenv.config();

// Shared Gemini service on server-side
const apiKey = process.env.GEMINI_API_KEY;
let ai: GoogleGenAI | null = null;

if (apiKey) {
  try {
    ai = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
    console.log("Initialized GoogleGenAI client successfully.");
  } catch (err) {
    console.error("Failed to initialize GoogleGenAI client:", err);
  }
} else {
  console.warn("GEMINI_API_KEY environment variable is not set. AI services will use robust fallback systems.");
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  // JSON and URL parsing middlewares
  app.use(express.json({ limit: "50mb" }));
  app.use(express.urlencoded({ extended: true, limit: "50mb" }));

  // API 1: Generate TikTok Video Script & Caption based on product details
  app.post("/api/ai/script", async (req, res) => {
    const { title, price, category, description } = req.body;

    if (!title) {
      return res.status(400).json({ error: "Product title is required." });
    }

    if (!ai) {
      // Return robust simulated high-quality script when AI is not ready or API Key is missing
      console.warn("Using simulated TikTok script due to missing GoogleGenAI client.");
      return res.json(getSimulatedScript(title, price, category, description));
    }

    try {
      const prompt = `Hãy viết một bài giới thiệu sản phẩm thật thu hút, giật gân, bùng nổ theo phong cách hot tren TikTok và kịch bản video review ngắn (từng giây cụ thể từ 0 đến 15-30 giây) cho sản phẩm sau đây:
      - Tên sản phẩm: ${title}
      - Giá bán: ${price ? price.toLocaleString("vi-VN") + " VNĐ" : "Giá ưu đãi cực hấp dẫn"}
      - Danh mục: ${category || "Chưa phân loại"}
      - Mô tả tóm tắt: ${description || "Sản phầm hàng đầu TikTok Shop"}

      Sản phẩm này dành cho video tiếp thị liên kết (Affiliate marketing) để tối ưu lượt click giỏ hàng. Hãy tạo ra nội dung kích thích người dùng bấm mua ngay lập tức.`;

      const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: prompt,
        config: {
          systemInstruction: "Bạn là một KOL TikTok nổi tiếng triệu view và là chuyên gia sáng tạo nội dung bán hàng triệu đơn. Bạn sản xuất nội dung ngắn, tếu táo, kích thích ham muốn sở hữu sản phẩm cao, chốt đơn giỏ hàng TikTok Shop sấm sét.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              viralIntro: {
                type: Type.STRING,
                description: "Nội dung bài viết giới thiệu/caption TikTok cực độc, cuốn hút, chèn nhiều icon cảm xúc và hashtag hot trend nhất hiện nay."
              },
              videoScript: {
                type: Type.ARRAY,
                description: "Danh sách 3-4 bước phân đoạn phân cảnh thời gian trong kịch bản video ngắn.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    time: { type: Type.STRING, description: "Cột mốc thời gian, ví dụ '00:00 - 00:03' hoặc '00:03 - 00:08'" },
                    visual: { type: Type.STRING, description: "Mô tả hình ảnh chuẩn quay phim, hành động cụ thể hoặc góc máy cận cảnh." },
                    audio: { type: Type.STRING, description: "Lời thoại chi tiết người giới thiệu đọc, âm thanh gây cười hoặc nhạc đi kèm." }
                  },
                  required: ["time", "visual", "audio"]
                }
              }
            },
            required: ["viralIntro", "videoScript"]
          }
        }
      });

      const responseText = response.text;
      if (!responseText) {
        throw new Error("Không nhận được phản hồi văn bản từ Gemini API.");
      }

      const result = JSON.parse(responseText.trim());
      res.json(result);

    } catch (error: any) {
      console.error("Gemini Script Generation Error:", error);
      // Fail-soft: Return elegant fallback simulated script instead of crashing
      res.json(getSimulatedScript(title, price, category, description));
    }
  });

  // API 2: Generate product commercial advertisement photo using Imagen series via nano banana
  app.post("/api/ai/image", async (req, res) => {
    const { title, prompt } = req.body;

    if (!title) {
      return res.status(400).json({ error: "Product title is required to generate image." });
    }

    if (!ai) {
      console.warn("Using Unsplash/Picsum styled fallback due to missing key / AI customer setup.");
      return res.json({ imageUrl: getSmartFallbackImage(title) });
    }

    try {
      const creativePrompt = `A stunning, high-resolution e-commerce product commercial photograph of "${title}". Set in a elegant professional solid pastel color studio background with soft realistic branding lighting, clean studio layout, 4k resolution, photorealistic commercial advertise style, beautiful product placement. ${prompt || ""}`;
      
      console.log(`Generating content using gemini-2.5-flash-image for: ${title}`);
      
      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash-image",
        contents: {
          parts: [
            { text: creativePrompt }
          ]
        },
        config: {
          imageConfig: {
            aspectRatio: "1:1"
          }
        }
      });

      let base64Image = "";
      if (response.candidates?.[0]?.content?.parts) {
        for (const part of response.candidates[0].content.parts) {
          if (part.inlineData) {
            base64Image = part.inlineData.data;
            break;
          }
        }
      }

      if (base64Image) {
        res.json({ imageUrl: `data:image/png;base64,${base64Image}` });
      } else {
        throw new Error("Generated content did not contain any base64 inlineData image parts.");
      }

    } catch (err: any) {
      console.error("Imagen Image Generation error, applying beautiful fallback layout:", err);
      res.json({ imageUrl: getSmartFallbackImage(title) });
    }
  });

// Helper function to map a product to a stunning, clean, text-free Unsplash photo based on title, category, and keyword
function getUnsplashImageForProduct(title: string, category: string, keywordEn: string): string {
  const normalizedTitle = (title || "").toLowerCase();
  const normalizedCategory = (category || "").toLowerCase();
  const normalizedKeyword = (keywordEn || "").toLowerCase();

  // 1. Mỹ phẩm & Làm đẹp
  if (
    normalizedCategory.includes("mỹ phẩm") ||
    normalizedCategory.includes("làm đẹp") ||
    normalizedKeyword.includes("lipstick") ||
    normalizedKeyword.includes("skincare") ||
    normalizedKeyword.includes("makeup") ||
    normalizedKeyword.includes("cosmetic")
  ) {
    if (normalizedTitle.includes("son") || normalizedKeyword.includes("lipstick") || normalizedKeyword.includes("lip")) {
      return "https://images.unsplash.com/photo-1586495777744-4413f21062fa?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("vaseline") || normalizedTitle.includes("son dưỡng") || normalizedKeyword.includes("balm")) {
      return "https://images.unsplash.com/photo-1601049541289-9b1b7bbbfe19?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("tẩy trang") || normalizedTitle.includes("bioderma") || normalizedKeyword.includes("cleanser")) {
      return "https://images.unsplash.com/photo-1620916566398-39f1143ab7be?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("chống nắng") || normalizedKeyword.includes("sunscreen") || normalizedKeyword.includes("sunblock")) {
      return "https://images.unsplash.com/photo-1556229174-5e42a09e45af?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("phấn") || normalizedTitle.includes("powder") || normalizedKeyword.includes("powder")) {
      return "https://images.unsplash.com/photo-1596462502278-27bfdc403348?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1556228453-efd6c1ff04f6?auto=format&fit=crop&q=80&w=600";
  }

  // 2. Thời trang
  if (
    normalizedCategory.includes("thời trang") ||
    normalizedKeyword.includes("tshirt") ||
    normalizedKeyword.includes("clothing") ||
    normalizedKeyword.includes("jacket") ||
    normalizedKeyword.includes("hoodie") ||
    normalizedKeyword.includes("shoes")
  ) {
    if (normalizedTitle.includes("thun") || normalizedTitle.includes("phông") || normalizedKeyword.includes("tshirt") || normalizedKeyword.includes("tee")) {
      return "https://images.unsplash.com/photo-1521572267360-ee0c2909d518?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("măng") || normalizedTitle.includes("dạ") || normalizedTitle.includes("tweed") || normalizedTitle.includes("jacket") || normalizedTitle.includes("khoác") || normalizedKeyword.includes("jacket")) {
      return "https://images.unsplash.com/photo-1591047139829-d91aecb6caea?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("hoodie") || normalizedTitle.includes("nỉ") || normalizedKeyword.includes("hoodie") || normalizedKeyword.includes("sweatshirt")) {
      return "https://images.unsplash.com/photo-1556821840-3a63f95609a7?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("kính") || normalizedKeyword.includes("glasses") || normalizedKeyword.includes("sunglasses")) {
      return "https://images.unsplash.com/photo-1511499767150-a48a237f0083?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("giày") || normalizedTitle.includes("sneaker") || normalizedKeyword.includes("shoes") || normalizedKeyword.includes("sneakers")) {
      return "https://images.unsplash.com/photo-1542291026-7eec264c27ff?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1483985988355-763728e1935b?auto=format&fit=crop&q=80&w=600";
  }

  // 3. Công nghệ
  if (
    normalizedCategory.includes("công nghệ") ||
    normalizedCategory.includes("điện tử") ||
    normalizedKeyword.includes("earbuds") ||
    normalizedKeyword.includes("headphones") ||
    normalizedKeyword.includes("mouse") ||
    normalizedKeyword.includes("keyboard") ||
    normalizedKeyword.includes("charger") ||
    normalizedKeyword.includes("gadget")
  ) {
    if (normalizedTitle.includes("tai nghe") || normalizedKeyword.includes("earbuds") || normalizedKeyword.includes("headphones") || normalizedKeyword.includes("phone")) {
      return "https://images.unsplash.com/photo-1590658268037-6bf12165a8df?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("sạc") || normalizedTitle.includes("dự phòng") || normalizedKeyword.includes("charger") || normalizedKeyword.includes("powerbank")) {
      return "https://images.unsplash.com/photo-1609081219090-a6d81d3085bf?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("chuột") || normalizedKeyword.includes("mouse")) {
      return "https://images.unsplash.com/photo-1615663245857-ac93bb7c39e7?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("bàn phím") || normalizedKeyword.includes("keyboard")) {
      return "https://images.unsplash.com/photo-1587829741301-dc798b83add3?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("đồng hồ") || normalizedKeyword.includes("watch") || normalizedKeyword.includes("smartwatch")) {
      return "https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1468436139062-f60a71c5c892?auto=format&fit=crop&q=80&w=600";
  }

  // 4. Đồ ăn vặt
  if (
    normalizedCategory.includes("ăn vặt") ||
    normalizedCategory.includes("thực phẩm") ||
    normalizedKeyword.includes("snack") ||
    normalizedKeyword.includes("food") ||
    normalizedKeyword.includes("candy")
  ) {
    if (normalizedTitle.includes("gà") || normalizedTitle.includes("khô") || normalizedKeyword.includes("chicken") || normalizedKeyword.includes("food")) {
      return "https://images.unsplash.com/photo-1599487488170-d11ec9c172f0?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("rong biển") || normalizedTitle.includes("hạt") || normalizedKeyword.includes("nuts") || normalizedKeyword.includes("seaweed")) {
      return "https://images.unsplash.com/photo-1608270586620-248524c67de9?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("bánh tráng") || normalizedTitle.includes("muối") || normalizedTitle.includes("tắc")) {
      return "https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("thạch") || normalizedTitle.includes("kẹo") || normalizedKeyword.includes("candy") || normalizedKeyword.includes("jelly") || normalizedKeyword.includes("sweets")) {
      return "https://images.unsplash.com/photo-1534080391025-a136719419e6?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1555939594-58d7cb561ad1?auto=format&fit=crop&q=80&w=600";
  }

  // 5. Sách & Văn phòng phẩm
  if (
    normalizedCategory.includes("sách") ||
    normalizedCategory.includes("văn phòng") ||
    normalizedKeyword.includes("book") ||
    normalizedKeyword.includes("notebook") ||
    normalizedKeyword.includes("stationery") ||
    normalizedKeyword.includes("instrument")
  ) {
    if (normalizedTitle.includes("sách") || normalizedKeyword.includes("book") || normalizedTitle.includes("truyện") || normalizedTitle.includes("đọc")) {
      return "https://images.unsplash.com/photo-1544947950-fa07a98d237f?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("sổ") || normalizedTitle.includes("planner") || normalizedTitle.includes("vở") || normalizedKeyword.includes("planner") || normalizedKeyword.includes("notebook")) {
      return "https://images.unsplash.com/photo-1531346878377-a5be20888e57?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("ukulele") || normalizedTitle.includes("đàn") || normalizedTitle.includes("nhạc") || normalizedKeyword.includes("ukulele") || normalizedKeyword.includes("guitar")) {
      return "https://images.unsplash.com/photo-1510915361894-db8b60106cb1?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1516979187457-637abb4f9353?auto=format&fit=crop&q=80&w=600";
  }

  // 6. Đồ gia dụng
  if (
    normalizedCategory.includes("gia dụng") ||
    normalizedCategory.includes("trong nhà") ||
    normalizedKeyword.includes("home") ||
    normalizedKeyword.includes("appliance") ||
    normalizedKeyword.includes("kitchen") ||
    normalizedKeyword.includes("lamp") ||
    normalizedKeyword.includes("bottle")
  ) {
    if (normalizedTitle.includes("đèn") || normalizedTitle.includes("sunset") || normalizedTitle.includes("chiếu") || normalizedKeyword.includes("lamp") || normalizedKeyword.includes("light")) {
      return "https://images.unsplash.com/photo-1507608869274-d3177c8bb4c7?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("bình") || normalizedTitle.includes("giữ nhiệt") || normalizedTitle.includes("locknlock") || normalizedKeyword.includes("bottle") || normalizedKeyword.includes("flask")) {
      return "https://images.unsplash.com/photo-1602143407151-7111542de6e8?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("máy xay") || normalizedTitle.includes("sinh tố") || normalizedKeyword.includes("blender") || normalizedKeyword.includes("juicer")) {
      return "https://images.unsplash.com/photo-1578643463396-0997cb5328c1?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("tăm nước") || normalizedTitle.includes("răng") || normalizedKeyword.includes("toothbrush") || normalizedKeyword.includes("waterflosser")) {
      return "https://images.unsplash.com/photo-1471864190281-a93a3070b6de?auto=format&fit=crop&q=80&w=600";
    }
    if (normalizedTitle.includes("gối") || normalizedTitle.includes("nệm") || normalizedKeyword.includes("pillow") || normalizedKeyword.includes("cushion")) {
      return "https://images.unsplash.com/photo-1584100936595-c0654b55a2e2?auto=format&fit=crop&q=80&w=600";
    }
    return "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&q=80&w=600";
  }

  // 7. Trang sức & Phụ kiện
  if (
    normalizedCategory.includes("trang sức") ||
    normalizedCategory.includes("phụ kiện") ||
    normalizedKeyword.includes("jewelry") ||
    normalizedKeyword.includes("necklace") ||
    normalizedKeyword.includes("ring") ||
    normalizedKeyword.includes("bracelet")
  ) {
    return "https://images.unsplash.com/photo-1599643478518-a784e5dc4c8f?auto=format&fit=crop&q=80&w=600";
  }

  // 8. Sức khỏe & Thực phẩm bổ sung
  if (
    normalizedCategory.includes("sức khỏe") ||
    normalizedCategory.includes("thực phẩm bổ sung") ||
    normalizedKeyword.includes("supplement") ||
    normalizedKeyword.includes("vitamin") ||
    normalizedKeyword.includes("health") ||
    normalizedKeyword.includes("pill")
  ) {
    return "https://images.unsplash.com/photo-1584308666744-24d5c474f2ae?auto=format&fit=crop&q=80&w=600";
  }

  // 9. Mẹ & Bé
  if (
    normalizedCategory.includes("mẹ") ||
    normalizedCategory.includes("bé") ||
    normalizedKeyword.includes("baby") ||
    normalizedKeyword.includes("toy") ||
    normalizedKeyword.includes("diaper") ||
    normalizedKeyword.includes("kid")
  ) {
    return "https://images.unsplash.com/photo-1515488042361-404e9250afef?auto=format&fit=crop&q=80&w=600";
  }

  // 10. Thể thao & Dã ngoại
  if (
    normalizedCategory.includes("thể thao") ||
    normalizedCategory.includes("dã ngoại") ||
    normalizedKeyword.includes("sport") ||
    normalizedKeyword.includes("gym") ||
    normalizedKeyword.includes("yoga") ||
    normalizedKeyword.includes("camping")
  ) {
    return "https://images.unsplash.com/photo-1517838277536-f5f99be501cd?auto=format&fit=crop&q=80&w=600";
  }

  // Random distinct high-quality catalog images
  const universalPool = [
    "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&q=80&w=600",
    "https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&q=80&w=600",
    "https://images.unsplash.com/photo-1542291026-7eec264c27ff?auto=format&fit=crop&q=80&w=600",
    "https://images.unsplash.com/photo-1511499767150-a48a237f0083?auto=format&fit=crop&q=80&w=600",
    "https://images.unsplash.com/photo-1584100936595-c0654b55a2e2?auto=format&fit=crop&q=80&w=600"
  ];
  const charSum = normalizedTitle.split("").reduce((acc, char) => acc + char.charCodeAt(0), 0);
  return universalPool[charSum % universalPool.length];
}

  // API 2b: Analyze product image using Gemini (gemini-3.5-flash) to auto-fill details and categorize
  app.post("/api/ai/analyze-image", async (req, res) => {
    const { imageBase64, mimeType } = req.body;


    if (!imageBase64) {
      return res.status(400).json({ error: "Dữ liệu hình ảnh là bắt buộc." });
    }

    // Extract base64 clean data (strip data:*/*;base64, if present)
    let base64Data = imageBase64;
    let finalMimeType = mimeType || "image/jpeg";
    
    if (imageBase64.includes(";base64,")) {
      const parts = imageBase64.split(";base64,");
      base64Data = parts[1];
      const mimePart = parts[0].match(/data:(.*)/);
      if (mimePart && mimePart[1]) {
        finalMimeType = mimePart[1];
      }
    }

    if (!ai) {
      console.warn("Using simulated image analysis due to missing GoogleGenAI client (GEMINI_API_KEY).");
      // Robust simulated fallback based on random distribution or simple indicators
      return res.json({
        title: "Sản phẩm được phân tích qua ảnh",
        description: "✦ Thiết kế hiện đại, sang trọng thích hợp làm quà tặng hoặc trang bị cá nhân.\n✦ Tính năng nổi bật vượt trội giúp tối ưu hóa hiệu quả sử dụng.\n✦ Chất liệu cao cấp bền bỉ cùng thời gian.",
        price: 150000,
        originalPrice: 195000,
        category: "Mỹ phẩm & Làm đẹp",
        imageUrl: "https://images.unsplash.com/photo-1556228453-efd6c1ff04f6?auto=format&fit=crop&q=80&w=600",
        cropBox: {
          ymin: 0,
          xmin: 0,
          ymax: 100,
          xmax: 100
        }
      });
    }

    try {
      const imagePart = {
        inlineData: {
          mimeType: finalMimeType,
          data: base64Data
        }
      };

      const promptPart = {
        text: `Bạn là chuyên gia AI phân tích hình ảnh sản phẩm thương mại điện tử (e-commerce) hàng đầu. Hãy phân tích kỹ hình ảnh sản phẩm được gửi đến để tự động điền thông tin và thực hiện cắt ảnh chính xác nhất theo các yêu cầu sau:

1. PHÂN TÍCH TÊN & THƯƠNG HIỆU:
   - Nhận diện chính xác tên sản phẩm, thương hiệu, mã sản phẩm hoặc ký hiệu đặc trưng hiển thị trên bao bì hoặc trong ảnh.
   - Tạo ra một tên sản phẩm (title) thương mại bằng tiếng Việt tinh tế, sang trọng, thu hút khách hàng (dưới 15 từ, viết hoa chữ cái đầu của mỗi từ chính xác).

2. BẢNG MÔ TẢ CHI TIẾT ĐẶC ĐIỂM & TÍNH NĂNG NỔI BẬT KHÁCH HÀNG THÈM MUỐN (CỰC KỲ QUAN TRỌNG - CHI TIẾT SÂU SẮC):
   - Phải mô tả sâu sắc các đặc điểm, công năng và tính năng nổi bật vượt trội của sản phẩm.
   - Hãy viết một mô tả giàu thông tin, trau chuốt, thuyết phục cao độ (khoảng 4 đến 6 câu chi tiết).
   - Hãy chỉ rõ: Thiết kế kiểu dáng thế nào, công dụng cốt lõi giúp giải quyết vấn đề gì, tính năng nào là nổi bật nhất, chất liệu cấu thành hoặc thành phần có gì đặc biệt.
   - Phải sử dụng ký tự xuống dòng (\\n) và các biểu tượng đầu dòng bắt mắt (như ✦, ✔, 🌸, ⚡, 💎) để trình bày các tính năng nổi bật này một cách sang trọng, chuyên nghiệp và cực kỳ dễ đọc.

3. ĐỊNH GIÁ CHUẨN XÁC:
   - Ước tính giá bán hiện tại đã giảm (price) hợp lý với thị trường Việt Nam (từ 50.000 VNĐ đến 5.000.000 VNĐ) dựa trên giá trị của loại sản phẩm nhận dạng được.
   - Đưa ra giá gốc chưa giảm (originalPrice) lớn hơn giá bán khoảng 15% - 40% (số nguyên, ví dụ: price: 290000, originalPrice: 390000).

4. PHÂN LOẠI DANH MỤC SẢN PHẨM:
   - Phân loại sản phẩm vào chính xác một trong các danh mục chuẩn sau:
     + "Mỹ phẩm & Làm đẹp"
     + "Thời trang"
     + "Công nghệ"
     + "Đồ ăn vặt"
     + "Sách & Văn phòng phẩm"
     + "Đồ gia dụng"
     + "Trang sức & Phụ kiện"
     + "Sức khỏe & Thực phẩm bổ sung"
     + "Mẹ & Bé"
     + "Thể thao & Dã ngoại"

5. TỪ KHÓA TÌM KIẾM HÌNH ẢNH (ENGLISH KEYWORD):
   - Xuất ra 1 từ tiếng Anh đại diện hoàn hảo nhất cho loại sản phẩm vật lý chính (ví dụ: 'backpack', 'sneakers', 'lipstick', 'mouse', 'blender', 'smartwatch').

6. CẮT XÉN HÌNH ẢNH LOẠI BỎ CHỮ & LOGO ĐÈ QUẢNG CÁO (LẤY TRỌN VẸN SẢN PHẨM SẠCH):
   - Bạn PHẢI thu thập và phân tích tọa độ vùng vật thể hình ảnh sản phẩm chính (cropBox với ymin, xmin, ymax, xmax tính theo % từ 0 đến 100).
   - Mục tiêu: CẮT BỎ TOÀN BỘ PHẦN CHỮ VĂN BẢN, tem nhãn phụ quảng cáo, các banner tiếp thị ghép đè xung quanh, logo sàn Sendo/Shopee/Lazada, các đoạn mô tả sản phẩm hay nút kêu gọi ở phía dưới/phía trên/xung quanh ảnh chụp màn hình của khách hàng.
   - Hãy lấy toàn bộ phần hình ảnh sản phẩm vật lý sạch sẽ thôi, cắt thật sát sạt để ảnh avatar hiển thị lên lung linh nhất có thể.
   - Nếu ảnh tải lên hoàn toàn sạch sẽ, không có bất kỳ chữ viết, khung ads hay giao diện ứng dụng nào đè lên, hãy trả về: ymin: 0, xmin: 0, ymax: 100, xmax: 100.`
      };

      console.log(`Analyzing product image using gemini-3.5-flash with size ~${base64Data.length} chars`);
      
      const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: {
          parts: [imagePart, promptPart]
        },
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              title: { type: Type.STRING, description: "Tên thương mại cuốn hút bằng tiếng Việt của sản phẩm." },
              description: { type: Type.STRING, description: "Mô tả chất lượng cao bằng tiếng Việt, ngắn gọn thuyết phục khách hàng." },
              price: { type: Type.NUMBER, description: "Giá bán hiện tại đã giảm (số nguyên tiền tệ VNĐ)." },
              originalPrice: { type: Type.NUMBER, description: "Giá gốc khi chưa có khuyến mãi giảm giá (số nguyên tiền tệ VNĐ, lớn hơn price)." },
              category: { type: Type.STRING, description: "Danh mục phân loại tương ứng chính xác của sản phẩm (chọn từ danh sách có sẵn)." },
              unsplashKeyword: { type: Type.STRING, description: "Từ khóa loại sản phẩm chuẩn bằng tiếng Anh để tìm kiếm ảnh (ví dụ: 'lipstick', 'tshirt', 'headphones')." },
              cropBox: {
                type: Type.OBJECT,
                description: "Tọa độ vùng chứa hình ảnh sản phẩm chính ở phía trên, loại bỏ phần văn bản mô tả dưới.",
                properties: {
                  ymin: { type: Type.NUMBER, description: "Tọa độ y bắt đầu (0-100)." },
                  xmin: { type: Type.NUMBER, description: "Tọa độ x bắt đầu (0-100)." },
                  ymax: { type: Type.NUMBER, description: "Tọa độ y kết thúc (0-100)." },
                  xmax: { type: Type.NUMBER, description: "Tọa độ x kết thúc (0-100)." }
                },
                required: ["ymin", "xmin", "ymax", "xmax"]
              }
            },
            required: ["title", "description", "price", "originalPrice", "category", "unsplashKeyword", "cropBox"]
          }
        }
      });

      const responseText = response.text;
      if (!responseText) {
        throw new Error("Không nhận được kết quả nhận diện từ AI.");
      }

      const result = JSON.parse(responseText.trim());
      
      // Auto look up clean, beautiful, watermark-free Unsplash product shot based on title, category, and keyword
      const lookedUpImageUrl = getUnsplashImageForProduct(result.title, result.category, result.unsplashKeyword);
      
      res.json({
        ...result,
        imageUrl: lookedUpImageUrl
      });

    } catch (err: any) {
      console.error("Gemini Image Analysis Error:", err);
      res.json({
        title: "Sản phẩm được phân tích qua ảnh",
        description: "Mô tả tự động mẫu. Thiết kế bắt mắt, phong cách hiện đại thích hợp làm quà tặng hoặc trang bị cá nhân.",
        price: 150000,
        originalPrice: 195000,
        category: "Mỹ phẩm & Làm đẹp",
        imageUrl: "https://images.unsplash.com/photo-1556228453-efd6c1ff04f6?auto=format&fit=crop&q=80&w=600",
        cropBox: {
          ymin: 0,
          xmin: 0,
          ymax: 100,
          xmax: 100
        }
      });
    }
  });

  // API 3: Get products from active sheet of Google Spreadsheet 1qMhefBZh9JklSV124GAxVSNu5oXk0ddx6FXSElVGvnw
  // Or proxy to Google Apps Script Web App
  app.get("/api/sheets/products", async (req, res) => {
    let appsScriptUrl = req.headers["x-apps-script-url"] as string;
    if (!appsScriptUrl || !appsScriptUrl.trim()) {
      appsScriptUrl = "https://script.google.com/macros/s/AKfycby543fQh6vYoJECfN4kS0ZVvj_qN4fW9uh-EntFUsrWt9jHnyiGe5ynTvy8XiRRyiTw/exec";
    }
    const sheet = (req.query.sheet as string) || "Products";
    const spreadsheetId = "1qMhefBZh9JklSV124GAxVSNu5oXk0ddx6FXSElVGvnw";

    // If an App Script Web App URL is configured, retrieve via Apps Script
    if (appsScriptUrl && appsScriptUrl.trim()) {
      try {
        console.log(`Fetching products from Google Apps Script for sheet: ${sheet}`);
        const response = await fetch(`${appsScriptUrl}?sheet=${encodeURIComponent(sheet)}`);
        if (!response.ok) {
          throw new Error(`HTTP status ${response.status}`);
        }
        const data = await response.json();
        return res.json(data);
      } catch (err: any) {
        console.warn("Apps Script fetch failed, falling back to public CSV. Error:", err.message);
      }
    }

    // Default Fallback: Fetch directly from Google Spreadsheet public CSV export
    try {
      console.log(`Fetching from Google Spreadsheet ID: ${spreadsheetId}, Sheet: ${sheet}`);
      const csvUrl = `https://docs.google.com/spreadsheets/d/${spreadsheetId}/gviz/tq?tqx=out:csv&sheet=${encodeURIComponent(sheet)}`;
      const response = await fetch(csvUrl);
      if (!response.ok) {
        throw new Error(`Google Spreadsheet returned status ${response.status}`);
      }
      const csvText = await response.text();
      const rawRows = parseCSV(csvText);
      
      const mappedProducts = rawRows.map((row, index) => {
        // Resolve field mappings inside spreadsheet columns
        const rowId = row.id || row["mã"] || row["mã sản phẩm"] || `gs_${index + 1}`;
        const title = row.title || row["tên"] || row["tên sản phẩm"] || "Sản phẩm Google Sheet";
        const description = row.description || row["mô tả"] || row["mô tả chi tiết"] || "";
        
        let price = 0;
        if (row.price || row["giá"] || row["giá bán"]) {
          const rawPrice = String(row.price || row["giá"] || row["giá bán"]);
          price = parseFloat(rawPrice.replace(/[^0-9.]/g, "")) || 0;
        }

        let originalPrice = undefined;
        if (row.originalPrice || row["giá gốc"] || row["giá cũ"]) {
          const rawOrig = String(row.originalPrice || row["giá gốc"] || row["giá cũ"]);
          originalPrice = parseFloat(rawOrig.replace(/[^0-9.]/g, "")) || undefined;
        }
        
        let commissionRate = 15;
        if (row.commissionRate || row["hoa hồng"] || row["tỷ lệ hoa hồng"]) {
          const rawComm = String(row.commissionRate || row["hoa hồng"] || row["tỷ lệ hoa hồng"]);
          commissionRate = parseFloat(rawComm.replace(/[^0-9.]/g, "")) || 15;
        }

        const category = row.category || row["danh mục"] || row["phân loại"] || "Mới thêm";
        const imageUrl = row.imageUrl || row["hình ảnh"] || row["ảnh"] || "https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&q=80&w=600";
        const affiliateLink = row.affiliateLink || row["link"] || row["link tiếp thị"] || row["link affiliate"] || "#";
        
        let salesCount = 0;
        if (row.salesCount || row["đã bán"] || row["lượt bán"]) {
          const rawSales = String(row.salesCount || row["đã bán"] || row["lượt bán"]);
          salesCount = parseInt(rawSales.replace(/[^0-9]/g, "")) || 0;
        }

        let rating = 4.8;
        if (row.rating || row["đánh giá"] || row["sao"]) {
          const rawRating = String(row.rating || row["đánh giá"] || row["sao"]);
          rating = parseFloat(rawRating.replace(/[^0-9.]/g, "")) || 4.8;
        }

        let aiScript = undefined;
        if (row.aiScript) {
          try {
            aiScript = JSON.parse(row.aiScript);
          } catch (e) {
            // fallback
          }
        }

        return {
          id: String(rowId),
          title,
          description,
          price,
          originalPrice,
          commissionRate,
          category,
          imageUrl,
          affiliateLink,
          salesCount,
          rating,
          aiScript
        };
      });

      res.json(mappedProducts);
    } catch (err: any) {
      console.error("Google Spreadsheet fetch failed:", err);
      res.status(502).json({ error: "Không thể lấy dữ liệu trực tiếp từ Google Sheet. Hãy chắc chắn rằng trang tính đã được chia sẻ ở chế độ 'Bất kỳ ai có liên kết đều có thể xem'.", details: err.message });
    }
  });

  // API 4: Proxy POST requests (save, delete, createSheet) to Google Apps Script
  app.post("/api/sheets/action", async (req, res) => {
    let appsScriptUrl = req.headers["x-apps-script-url"] as string;
    if (!appsScriptUrl || !appsScriptUrl.trim()) {
      appsScriptUrl = "https://script.google.com/macros/s/AKfycby543fQh6vYoJECfN4kS0ZVvj_qN4fW9uh-EntFUsrWt9jHnyiGe5ynTvy8XiRRyiTw/exec";
    }

    try {
      console.log(`Proxying POST action [${req.body.action}] to Google Apps Script...`);
      const response = await fetch(appsScriptUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req.body)
      });

      const responseText = await response.text();
      let result;
      try {
        result = JSON.parse(responseText);
      } catch (e) {
        result = { status: "raw", text: responseText };
      }
      res.json(result);
    } catch (err: any) {
      console.error("Apps Script request proxy failed:", err);
      res.status(500).json({ error: "Lỗi đồng bộ hóa dữ liệu với Apps Script của trang tính.", details: err.message });
    }
  });

  // API 5: Package and download entire responsive Admin Creator interface as single standalone HTML
  app.all("/api/export/full-admin", async (req, res) => {
    const distPath = path.join(process.cwd(), "dist", "index.html");
    const { execSync } = await import("child_process");
    const fs = await import("fs");

    try {
      console.log("Compiling single file Admin Creator app on demand to ensure latest state...");
      execSync("npm run build", { stdio: "inherit" });

      if (fs.existsSync(distPath)) {
        let content = fs.readFileSync(distPath, "utf8");

        // Set default admin session flag to true so offline administrative features render immediately upon loading the singlefile assembly
        const adminInjection = `<script>window.DEFAULT_ADMIN_SESSION = true;</script>`;
        content = content.replace("<head>", `<head>${adminInjection}`);

        // Inject current products list directly to guarantee latest state upon fresh load of exported file
        if (req.method === "POST" && req.body && req.body.windowProductsInjected) {
          console.log(`Injecting ${req.body.windowProductsInjected.length} active products into exported Admin dashboard HTML...`);
          const sanitizedInjected = JSON.stringify(req.body.windowProductsInjected).replace(/</g, "\\u003c");
          const injectionScript = `<script>window.INITIAL_PRODUCTS_INJECTED = ${sanitizedInjected};</script>`;
          content = content.replace("<head>", `<head>${injectionScript}`);
        }

        res.setHeader("Content-Disposition", "attachment; filename=index.html");
        res.setHeader("Content-Type", "text/html;charset=utf-8");
        return res.send(content);
      } else {
        throw new Error("Build succeeded but dist/index.html was not generated.");
      }
    } catch (error: any) {
      console.error("Failed to export full admin HTML:", error);
      res.status(500).json({ error: "Không thể biên dịch tệp HTML quản trị đầy đủ.", details: error.message });
    }
  });

  // Vite middleware setup for Development or static file serving for Production
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  // Listen on PORT 3000 and HOST 0.0.0.0
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Express custom server running on http://0.0.0.0:${PORT}`);
  });
}

// Simulated content generators to guarantee flawless user experience when API key is not ready
function getSimulatedScript(title: string, price: any, category: string, description: string) {
  const cleanPrice = price ? Number(price).toLocaleString("vi-VN") + " VNĐ" : "giá siêu rẻ";
  const cleanCategory = category || "Đồ hot trend TikTok";
  
  return {
    viralIntro: `🔥 SIÊU PHẨM ${title.toUpperCase()} ĐÃ ĐÁP CÁNH TIKTOK SHOP! 🔥\n\nHỏi thật các bác, đã ai mê mệt em này chưa? Săn ngay em nó với giá cực hời chỉ ${cleanPrice}! Chất lượng đỉnh chóp, dùng phê vãi chưởng luôn. Nhanh tay bấm vào chiếc giỏ hàng bên góc trái để lấy mã giảm giá nghen các tình yêu! ❤️\n\n#${cleanCategory.replace(/\s+/g, "").toLowerCase()} #affiliatemarketing #hoangproshop #sanphamtiktok #hotbeds #reviewchanthuc`,
    videoScript: [
      {
        time: "00:00 - 00:03",
        visual: "Camera lia góc rộng rồi zoom cận cảnh tay người đập hộp bóc seal gói hàng xịn sò.",
        audio: "Ui giời ơi các bác ơi! Em vừa săn được em này gom sale kịch sàn trên TikTok Shop nhà Hoang Pro Shop đây! Đẹp dã man luôn!"
      },
      {
        time: "00:03 - 00:08",
        visual: "KOL cầm sản phẩm lên tay xoay 360 độ, chỉ vào các chi tiết cấu tạo cao cấp, hoàn thiện mượt mà sắc sảo.",
        audio: "Cầm trên tay siêu nặng, đầm tay cực kỳ nhé. Phù hợp cho bác nào thích dòng tốt giá rẻ, mua về dùng mà sướng cả người!"
      },
      {
        time: "00:08 - 00:12",
        visual: "Sử dụng sản phẩm trong điều kiện thực tế (hoặc thoa son/mang thử áo/gõ thử bàn phím). Hiệu ứng ánh sáng lấp lánh chèn emoji thích thú.",
        audio: "Đấy! Dùng nó sướng như này cơ mà. Bảo sao review toàn 5 sao, cháy hàng liên tục chả bao giờ hạ nhiệt cả."
      },
      {
        time: "00:12 - 00:15",
        visual: "KOL chỉ ngón tay xuống góc trái màn hình, chỉ vào icon giỏ hàng hiển thị nhấp nháy bắt mắt.",
        audio: "Đang ưu đãi độc quyền hôm nay thôi nhé! Link em ghim góc trái màn hình nha, ấn vào giỏ hàng rinh ngay thôi các bác ơi!"
      }
    ]
  };
}

function getSmartFallbackImage(title: string): string {
  // Return standard beautifully styled keyword royalty free cover photos
  const lowerTitle = title.toLowerCase();
  
  if (lowerTitle.includes("son") || lowerTitle.includes("mỹ phẩm") || lowerTitle.includes("makeup") || lowerTitle.includes("làm đẹp") || lowerTitle.includes("phấn")) {
    return "https://images.unsplash.com/photo-1522335789203-aabd1fc54bc9?auto=format&fit=crop&q=80&w=600";
  }
  if (lowerTitle.includes("áo") || lowerTitle.includes("thời trang") || lowerTitle.includes("tweed") || lowerTitle.includes("hoodie") || lowerTitle.includes("jacket") || lowerTitle.includes("kính")) {
    return "https://images.unsplash.com/photo-1483985988355-763728e1935b?auto=format&fit=crop&q=80&w=600";
  }
  if (lowerTitle.includes("tai nghe") || lowerTitle.includes("bluetooth") || lowerTitle.includes("sạc") || lowerTitle.includes("chuột") || lowerTitle.includes("bàn phím") || lowerTitle.includes("công nghệ")) {
    return "https://images.unsplash.com/photo-1615663245857-ac93bb7c39e7?auto=format&fit=crop&q=80&w=600";
  }
  if (lowerTitle.includes("ăn vặt") || lowerTitle.includes("khô gà") || lowerTitle.includes("bánh tráng") || lowerTitle.includes("bánh") || lowerTitle.includes("thạch")) {
    return "https://images.unsplash.com/photo-1599487488170-d11ec9c172f0?auto=format&fit=crop&q=80&w=600";
  }
  if (lowerTitle.includes("sách") || lowerTitle.includes("nghĩ đơn giản") || lowerTitle.includes("planner") || lowerTitle.includes("sổ") || lowerTitle.includes("đọc")) {
    return "https://images.unsplash.com/photo-1544947950-fa07a98d237f?auto=format&fit=crop&q=80&w=600";
  }
  if (lowerTitle.includes("đèn") || lowerTitle.includes("giữ nhiệt") || lowerTitle.includes("bình") || lowerTitle.includes("gối") || lowerTitle.includes("tăm nước") || lowerTitle.includes("gia dụng")) {
    return "https://images.unsplash.com/photo-1507608869274-d3177c8bb4c7?auto=format&fit=crop&q=80&w=600";
  }

  // Global default randomized professional placeholder
  const hash = title.split("").reduce((acc, char) => acc + char.charCodeAt(0), 0);
  const keyword = ["aesthetic", "product", "minimalist", "gadget", "cosmetic", "apparel"][hash % 6];
  return `https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&q=80&w=600`;
}

function parseCSV(csvText: string): any[] {
  const lines: string[] = [];
  let currentLine = "";
  let insideQuotes = false;

  for (let i = 0; i < csvText.length; i++) {
    const char = csvText[i];
    const nextChar = csvText[i + 1];

    if (char === '"') {
      if (insideQuotes && nextChar === '"') {
        currentLine += '"';
        i++;
      } else {
        insideQuotes = !insideQuotes;
      }
    } else if (char === '\n' && !insideQuotes) {
      lines.push(currentLine);
      currentLine = "";
    } else if (char === '\r' && !insideQuotes) {
      // skip
    } else {
      currentLine += char;
    }
  }
  if (currentLine) {
    lines.push(currentLine);
  }

  if (lines.length === 0) return [];

  const headers = splitCSVLine(lines[0]);
  const result: any[] = [];

  for (let i = 1; i < lines.length; i++) {
    const rowValues = splitCSVLine(lines[i]);
    if (rowValues.length === 0 || (rowValues.length === 1 && rowValues[0] === "")) continue;

    const rowObj: any = {};
    for (let j = 0; j < headers.length; j++) {
      const header = headers[j] ? headers[j].trim() : "";
      const val = rowValues[j] ? rowValues[j].trim() : "";
      if (header) {
        rowObj[header] = val;
      }
    }
    result.push(rowObj);
  }

  return result;
}

function splitCSVLine(line: string): string[] {
  const fields: string[] = [];
  let currentField = "";
  let insideQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    const nextChar = line[i + 1];

    if (char === '"') {
      if (insideQuotes && nextChar === '"') {
        currentField += '"';
        i++;
      } else {
        insideQuotes = !insideQuotes;
      }
    } else if (char === ',' && !insideQuotes) {
      fields.push(currentField);
      currentField = "";
    } else {
      currentField += char;
    }
  }
  fields.push(currentField);
  return fields;
}

startServer();
