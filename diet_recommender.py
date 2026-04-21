"""
Diet Recommendation Engine
Maps cancer stage predictions to structured, clinically-informed daily meal plans.
"""

DIET_PLANS = {
    "Stage I": {
        "stage_label": "Stage I",
        "theme": "High-Protein & Antioxidant-Rich",
        "description": "Early-stage focus: build immunity, reduce inflammation, and support cellular repair.",
        "color": "#22c55e",
        "breakfast": {
            "title": "Power Breakfast",
            "items": [
                "2 scrambled eggs with spinach and cherry tomatoes",
                "1 cup Greek yogurt with blueberries and honey",
                "1 slice whole-grain toast with avocado",
                "Green tea or warm lemon water"
            ]
        },
        "lunch": {
            "title": "Immunity Boost Lunch",
            "items": [
                "Grilled chicken breast (150g) with quinoa",
                "Large mixed salad: leafy greens, walnuts, pomegranate seeds",
                "Olive oil & lemon dressing",
                "1 medium orange or kiwi"
            ]
        },
        "dinner": {
            "title": "Repair & Recovery Dinner",
            "items": [
                "Baked salmon (200g) with turmeric-ginger glaze",
                "Steamed broccoli and carrots",
                "Brown rice or lentil soup",
                "Chamomile tea"
            ]
        },
        "snacks": [
            "Handful of mixed nuts (almonds, walnuts)",
            "Apple slices with almond butter",
            "Carrot sticks with hummus"
        ],
        "supplements": ["Vitamin D3", "Omega-3 fish oil", "Vitamin C"],
        "avoid": ["Processed sugar", "Red meat", "Alcohol", "Fried foods"],
        "hydration": "8–10 glasses of water daily. Include green tea and fresh fruit juices."
    },

    "Stage II": {
        "stage_label": "Stage II",
        "theme": "Anti-Inflammatory & Treatment Support",
        "description": "Support ongoing treatment, manage side effects, and sustain energy levels.",
        "color": "#f59e0b",
        "breakfast": {
            "title": "Energy-Sustaining Breakfast",
            "items": [
                "Warm oatmeal with flaxseeds, chia seeds, and sliced banana",
                "2 boiled eggs or egg whites",
                "1 cup mixed berries (strawberries, raspberries, blueberries)",
                "Turmeric golden milk or green smoothie"
            ]
        },
        "lunch": {
            "title": "Anti-Inflammatory Lunch",
            "items": [
                "Lentil and vegetable soup or bean stew",
                "Grilled fish (tilapia or sardines) with herbs",
                "Steamed sweet potato",
                "Fresh cucumber and tomato salad"
            ]
        },
        "dinner": {
            "title": "Nourishing Dinner",
            "items": [
                "Stir-fried tofu or lean chicken with ginger and garlic",
                "Spinach and kale sauté with olive oil",
                "Whole wheat pasta or brown rice",
                "Warm ginger-turmeric tea"
            ]
        },
        "snacks": [
            "Pumpkin seeds with dried cranberries",
            "Low-fat cottage cheese with berries",
            "Whole grain crackers with nut butter"
        ],
        "supplements": ["Folate (B9)", "Vitamin D3", "Probiotics", "Zinc"],
        "avoid": ["Processed meats", "High-sugar drinks", "White bread", "Trans fats"],
        "hydration": "10–12 glasses of water daily. Coconut water and herbal teas recommended."
    },

    "Stage III": {
        "stage_label": "Stage III",
        "theme": "Soft Foods & Immune Fortification",
        "description": "Advanced stage: focus on easily digestible foods, caloric density, and immune support.",
        "color": "#f97316",
        "breakfast": {
            "title": "Gentle Morning Meal",
            "items": [
                "Creamy oatmeal porridge with honey and mashed banana",
                "Protein smoothie: spinach, almond milk, protein powder, berries",
                "Soft-boiled egg or scrambled eggs",
                "Warm herbal tea (ginger or chamomile)"
            ]
        },
        "lunch": {
            "title": "Soft & Nutritious Lunch",
            "items": [
                "Vegetable purée soup (carrot, pumpkin, or lentil)",
                "Mashed sweet potato with olive oil",
                "Steamed or poached fish (200g) flaked",
                "Blended fruit cup (papaya, mango, banana)"
            ]
        },
        "dinner": {
            "title": "Easy-Digest Dinner",
            "items": [
                "Well-cooked rice porridge (congee) with ginger and spring onion",
                "Soft-baked chicken or turkey (minced)",
                "Steamed zucchini and butternut squash",
                "Warm bone broth with herbs"
            ]
        },
        "snacks": [
            "Banana smoothie with almond milk",
            "Yogurt with soft fruits",
            "Avocado blended with olive oil"
        ],
        "supplements": ["High-calorie protein shakes", "Iron supplements", "Vitamin B complex", "Magnesium"],
        "avoid": ["Raw vegetables", "Spicy food", "Carbonated drinks", "Alcohol", "Processed foods"],
        "hydration": "12+ glasses of fluids daily. Electrolyte drinks, coconut water, and broths recommended."
    },

    "Stage IV": {
        "stage_label": "Stage IV",
        "theme": "Nutrient-Dense & Doctor-Guided Nutrition",
        "description": "Critical care stage: maximize nutrition absorption, manage symptoms, doctor-supervised diet.",
        "color": "#ef4444",
        "breakfast": {
            "title": "Nutrient-Dense Breakfast",
            "items": [
                "High-calorie protein shake (whey/pea protein + banana + almond butter)",
                "Soft scrambled eggs with cream cheese",
                "Avocado toast on soft bread (if tolerated)",
                "Warm bone broth or vegetable broth"
            ]
        },
        "lunch": {
            "title": "Calorie-Rich Liquid/Soft Lunch",
            "items": [
                "Cream of vegetable soup with added cream or coconut milk",
                "Blended chicken or fish purée",
                "Mashed potato with butter and full-fat milk",
                "Fruit sorbet or soft fruit gelatin"
            ]
        },
        "dinner": {
            "title": "Easy-Consume Dinner",
            "items": [
                "Smooth lentil or pea soup",
                "Soft-cooked fish or poultry (ground finely)",
                "Rice pudding with cinnamon",
                "Warm herbal tea with honey"
            ]
        },
        "snacks": [
            "High-calorie smoothie with protein powder and nut butter",
            "Full-fat yogurt with honey",
            "Blended dates and banana with milk"
        ],
        "supplements": ["Doctor-prescribed nutritional supplements", "Ensure/Boost nutrition drinks", "Vitamin D + Calcium", "Iron infusion if prescribed"],
        "avoid": ["Raw/undercooked foods", "Alcohol", "Caffeine in excess", "High-fiber rough foods"],
        "hydration": "Frequent small sips throughout day. IV hydration may be needed. Light broths, electrolyte solutions."
    }
}


# Map malignant tumor sub-types to cancer stages
SUBTYPE_TO_STAGE = {
    "mucinous_carcinoma": "Stage I",
    "MC": "Stage I",
    "papillary_carcinoma": "Stage II",
    "PC": "Stage II",
    "ductal_carcinoma": "Stage III",
    "DC": "Stage III",
    "lobular_carcinoma": "Stage IV",
    "LC": "Stage IV",
}

# Numeric stage labels for CNN model output
STAGE_LABELS = ["Stage I", "Stage II", "Stage III", "Stage IV"]


def get_diet_plan(stage: str) -> dict:
    """
    Returns the diet plan for a given cancer stage string.

    Args:
        stage: One of 'Stage I', 'Stage II', 'Stage III', 'Stage IV'

    Returns:
        Dict with keys: breakfast, lunch, dinner, snacks, supplements, avoid, hydration, theme, description, color
    """
    if stage not in DIET_PLANS:
        # Default to Stage I if unknown
        stage = "Stage I"
    return DIET_PLANS[stage]


def get_diet_for_subtype(subtype_code: str) -> dict:
    """
    Returns diet plan based on tumor sub-type code from filename.

    Args:
        subtype_code: e.g. 'DC', 'LC', 'MC', 'PC'
    """
    stage = SUBTYPE_TO_STAGE.get(subtype_code, "Stage II")
    return get_diet_plan(stage)


if __name__ == "__main__":
    # Quick test
    for stage in STAGE_LABELS:
        plan = get_diet_plan(stage)
        print(f"\n{'='*50}")
        print(f"  {stage}: {plan['theme']}")
        print(f"  Breakfast: {plan['breakfast']['items'][0]}")
        print(f"  Lunch: {plan['lunch']['items'][0]}")
        print(f"  Dinner: {plan['dinner']['items'][0]}")
