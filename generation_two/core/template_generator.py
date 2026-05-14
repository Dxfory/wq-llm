"""
Template Generator Module
Handles alpha expression generation using AI/LLM with smart Ollama integration
"""

import logging
import requests
import json
import re
from typing import List, Dict, Optional
import time

from ..ollama import OllamaManager, RegionThemeManager
from ..ollama.duplicate_detector import DuplicateDetector
from ..data_fetcher import OperatorFetcher, DataFieldFetcher, SmartSearchEngine
from .template_validator import TemplateValidator
from .expr_phase_policy import filter_operator_pool
from .runtime_generation_stats import get_runtime_generation_stats
from .algorithmic_template_generator import (
    AlgorithmicTemplateGenerator,
    final_expression_operator_gate,
)

logger = logging.getLogger(__name__)


class TemplateGenerator:
    """
    Generates alpha templates using AI/LLM
    
    Separated from simulation and testing logic for modularity.
    """
    
    def __init__(
        self, 
        credentials_path: str = None, 
        credentials: List[str] = None,  # New: allow passing credentials directly
        deepseek_api_key: str = None,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5-coder:7b",
        db_path: str = "generation_two_backtests.db"
    ):
        """
        Initialize template generator
        
        Args:
            credentials_path: Path to WorldQuant Brain credentials file
            credentials: Direct credentials as [username, password] (takes precedence over credentials_path)
            deepseek_api_key: DeepSeek API key for LLM generation
            ollama_url: Ollama server URL
            ollama_model: Ollama model name
            db_path: Path to database for storing compiler knowledge
        """
        self.credentials_path = credentials_path
        self._stored_credentials = credentials  # Store credentials in memory for re-authentication
        self.deepseek_api_key = deepseek_api_key
        self.db_path = db_path
        # Create session with cookie persistence enabled (default, but explicit)
        self.sess = requests.Session()
        # Ensure cookies are maintained across requests
        self.sess.cookies.clear()  # Start fresh
        
        # Initialize Ollama manager (smart with fallback)
        self.ollama_manager = OllamaManager(
            base_url=ollama_url,
            model=ollama_model
        )
        
        # Initialize theme manager
        self.theme_manager = RegionThemeManager()
        
        # Initialize duplicate detector
        self.duplicate_detector = DuplicateDetector()
        
        # Initialize template validator with self-correcting AST
        self.template_validator = None  # Will be initialized after data fields are loaded
        
        # Initialize data fetchers (will be set up after authentication)
        self.operator_fetcher = None
        self.data_field_fetcher = None
        self.search_engine = None
        
        if credentials_path or credentials:
            self.setup_auth()
            self._setup_data_fetchers()
    
    def setup_auth(self):
        """Setup authentication for WorldQuant Brain API with session persistence"""
        try:
            from requests.auth import HTTPBasicAuth
            
            # Try to get credentials from memory first (for re-authentication)
            if self._stored_credentials:
                username = self._stored_credentials[0]
                password = self._stored_credentials[1]
            elif self.credentials_path:
                # Try to read from file
                try:
                    with open(self.credentials_path, 'r') as f:
                        credentials = json.loads(f.read().strip())
                    username = credentials[0]
                    password = credentials[1]
                    # Store in memory for future re-authentication
                    self._stored_credentials = [username, password]
                except FileNotFoundError:
                    # File was deleted (e.g., temp file), try to use stored credentials
                    if self._stored_credentials:
                        username = self._stored_credentials[0]
                        password = self._stored_credentials[1]
                        logger.warning("Credentials file not found, using stored credentials from memory")
                    else:
                        raise Exception("Credentials file not found and no stored credentials available")
            else:
                raise Exception("No credentials provided (neither credentials_path nor credentials)")
            
            # Log credentials (masked for security)
            logger.info(f"Authenticating with username: {username}")
            logger.debug(f"Password length: {len(password)} characters")
            
            # Set auth on session itself to persist (like stone_age does)
            # This ensures auth is maintained for all requests
            self.sess.auth = HTTPBasicAuth(username, password)
            
            # Authenticate with WorldQuant Brain using HTTPBasicAuth (same as v2)
            auth_response = self.sess.post(
                'https://api.worldquantbrain.com/authentication',
                auth=HTTPBasicAuth(username, password)  # Also pass explicitly for this request
            )
            
            if auth_response.status_code == 201:
                logger.info("?Authentication successful")
                
                # Set session headers for all future requests (like v2 and stone_age do)
                self.sess.headers.update({
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                })
                
                # Verify cookies are set (for debugging)
                if self.sess.cookies:
                    logger.info(f"Session cookies set: {len(self.sess.cookies)} cookie(s)")
                    for cookie in self.sess.cookies:
                        logger.info(f"  Cookie: {cookie.name} (domain: {cookie.domain}, path: {cookie.path})")
                else:
                    logger.warning("⚠️ No cookies set after authentication - session may not persist")
                
                # Check for session token in headers (like v2 does)
                session_token = auth_response.headers.get('X-WQB-Session-Token')
                if session_token:
                    logger.info(f"Session token received: {session_token[:20]}...")
                    # Store in session headers for future requests
                    self.sess.headers.update({'X-WQB-Session-Token': session_token})
                
                # Verify session works by making a test GET request
                test_response = self.sess.get('https://api.worldquantbrain.com/operators', params={'limit': 1})
                if test_response.status_code == 200:
                    logger.info("?Session verified - authenticated requests work")
                else:
                    logger.warning(f"⚠️ Session verification failed: {test_response.status_code} - {test_response.text}")
            else:
                logger.error(f"?Authentication failed: {auth_response.status_code}")
                logger.error(f"Response: {auth_response.text}")
                raise Exception(f"Authentication failed: {auth_response.status_code}")
                
        except Exception as e:
            logger.error(f"?Failed to setup authentication: {e}")
            raise
    
    def _setup_data_fetchers(self):
        """Setup data fetchers for cold start (matching generation_one approach)"""
        try:
            # Initialize fetchers
            self.operator_fetcher = OperatorFetcher(session=self.sess)
            self.data_field_fetcher = DataFieldFetcher(session=self.sess)
            
            # Load operators on cold start (from file, matching generation_one)
            logger.info("Loading operators on cold start...")
            operators = self.operator_fetcher.fetch_operators()
            
            # Note: Data fields are fetched on-demand per region/delay/universe
            # We don't pre-fetch all regions to avoid unnecessary API calls
            # They will be cached when first requested
            
            # Initialize smart search engine with operators only
            # Data fields will be added when fetched
            if operators:
                self.search_engine = SmartSearchEngine(operators, {})
                logger.info(f"Smart search engine initialized with {len(operators)} operators")
            else:
                logger.warning("Could not initialize search engine - missing operators")
            
            # Initialize template validator (AST disabled by default, using prompt engineering only)
            # Will be updated with operators and fields when loaded
            self.template_validator = TemplateValidator(
                operators=operators if operators else [],
                data_fields=[],  # Will be updated per region
                ollama_manager=self.ollama_manager,
                db_path=self.db_path,
                use_ast=False  # Disable AST by default, use prompt engineering and database knowledge only
            )
            logger.info("?Template validator initialized (AST disabled, using prompt engineering and database knowledge)")
                
        except Exception as e:
            logger.warning(f"Could not setup data fetchers: {e}")
            # Non-critical, continue without search engine
    
    def make_api_request(self, method: str, url: str, max_retries: int = 2, **kwargs):
        """
        Make API request with automatic 401 reauthentication and session persistence
        Similar to v2's make_api_request method
        
        Args:
            method: HTTP method (GET, POST, PUT, PATCH, DELETE)
            url: Request URL
            max_retries: Maximum retry attempts on 401
            **kwargs: Additional arguments to pass to requests
            
        Returns:
            Response object
        """
        for attempt in range(max_retries):
            try:
                # Log request details for debugging
                logger.debug(f"Making {method} request to {url}")
                if self.sess.cookies:
                    logger.debug(f"Session has {len(self.sess.cookies)} cookie(s) - will be sent automatically")
                else:
                    logger.warning("⚠️ Session has no cookies - request may fail")
                
                if method.upper() == 'GET':
                    response = self.sess.get(url, **kwargs)
                elif method.upper() == 'POST':
                    response = self.sess.post(url, **kwargs)
                elif method.upper() == 'PUT':
                    response = self.sess.put(url, **kwargs)
                elif method.upper() == 'PATCH':
                    response = self.sess.patch(url, **kwargs)
                elif method.upper() == 'DELETE':
                    response = self.sess.delete(url, **kwargs)
                else:
                    raise ValueError(f"Unsupported HTTP method: {method}")
                
                logger.debug(f"Response status: {response.status_code}")
                
                # Check for 401 error - session expired
                if response.status_code == 401:
                    if attempt < max_retries - 1:
                        logger.warning(f"🔐 401 Unauthorized - Re-authenticating (attempt {attempt + 1}/{max_retries})")
                        self.setup_auth()
                        continue
                    else:
                        logger.error(f"🔐 Authentication failed after {max_retries} attempts")
                        raise Exception("Authentication failed after retries")
                
                # Check for 405 error - might indicate session issue
                if response.status_code == 405:
                    logger.error(f"?405 Method Not Allowed - This might indicate a session/authentication issue")
                    logger.error(f"Response: {response.text}")
                    if attempt < max_retries - 1:
                        logger.warning(f"Re-authenticating and retrying (attempt {attempt + 1}/{max_retries})")
                        self.setup_auth()
                        continue
                
                return response
                
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"🔐 API request failed, retrying: {e}")
                    time.sleep(1)
                    continue
                else:
                    raise e
        
        return None
    
    def generate_template_from_prompt(
        self, 
        prompt: str,
        region: str = "USA",
        use_ollama: bool = True
    ) -> Optional[str]:
        """
        Generate alpha template from a text prompt
        
        Args:
            prompt: Text prompt describing the alpha idea
            region: Region code for theme requirements
            use_ollama: Whether to try Ollama first
            
        Returns:
            Alpha expression string or None
        """
        # Get theme requirements
        theme_requirements = self.theme_manager.get_theme_requirements(region)
        dataset_categories = self.theme_manager.get_required_categories(region)
        
        # Try Ollama first (smart fallback)
        if use_ollama and self.ollama_manager.is_available:
            # Get avoidance context to prevent duplicates
            avoidance_context = self.duplicate_detector.get_avoidance_context(limit=10)
            
            # Get available operators and fields for enhanced prompt
            available_operators = None
            available_fields = None
            successful_patterns = None
            
            if self.operator_fetcher:
                available_operators = self.operator_fetcher.operators if hasattr(self.operator_fetcher, 'operators') else None
            
            if self.template_validator and self.template_validator.use_ast and self.template_validator.corrector:
                # Get AST-extracted patterns for better guidance
                successful_patterns = self.template_validator.corrector.get_successful_patterns(limit=5)
            
            # Get fields for the region if available
            try:
                region_fields = self.get_data_fields_for_region(region)
                if region_fields:
                    available_fields = region_fields
            except:
                pass  # Non-critical, continue without fields
            
            template = self.ollama_manager.generate_template(
                prompt,
                region=region,
                dataset_categories=dataset_categories if dataset_categories else None,
                avoid_duplicates_context=avoidance_context,
                available_operators=available_operators,
                available_fields=available_fields,
                successful_patterns=successful_patterns
            )
            
            if template:
                template = self._finalize_simulation_ready_expression(
                    template,
                    available_operators,
                    available_fields,
                )
                if not template:
                    return None
                # Check for duplicates
                if self.duplicate_detector.is_duplicate(template):
                    logger.warning(f"Generated duplicate template, retrying: {template[:50]}...")
                    # Retry once with stronger avoidance context
                    stronger_context = self.duplicate_detector.get_avoidance_context(limit=20)
                    # Get available operators and fields for retry
                    available_operators = None
                    available_fields = None
                    successful_patterns = None
                    
                    if self.operator_fetcher:
                        available_operators = self.operator_fetcher.operators if hasattr(self.operator_fetcher, 'operators') else None
                    
                    if self.template_validator and self.template_validator.use_ast and self.template_validator.corrector:
                        successful_patterns = self.template_validator.corrector.get_successful_patterns(limit=5)
                    
                    try:
                        region_fields = self.get_data_fields_for_region(region)
                        if region_fields:
                            available_fields = region_fields
                    except:
                        pass
                    
                    template = self.ollama_manager.generate_template(
                        prompt + "\n\nIMPORTANT: Avoid generating expressions similar to recent ones.",
                        region=region,
                        dataset_categories=dataset_categories if dataset_categories else None,
                        avoid_duplicates_context=stronger_context,
                        available_operators=available_operators,
                        available_fields=available_fields,
                        successful_patterns=successful_patterns
                    )
                    template = self._finalize_simulation_ready_expression(
                        template,
                        available_operators,
                        available_fields,
                    )
                
                if template and not self.duplicate_detector.is_duplicate(template):
                    # Register the new expression
                    self.duplicate_detector.register_expression(template, region)
                    logger.debug("Generated template using Ollama")
                    return template
                elif template:
                    logger.warning("Generated template is still a duplicate, skipping")
                    return None
        
        # Fallback to DeepSeek API
        if self.deepseek_api_key:
            return self._generate_with_deepseek(prompt, region, dataset_categories)
        
        # Final fallback
        logger.warning("No LLM available, using fallback generation")
        return self._generate_fallback_template(prompt, region)
        
        try:
            # Call DeepSeek API
            response = requests.post(
                'https://api.deepseek.com/v1/chat/completions',
                headers={
                    'Authorization': f'Bearer {self.deepseek_api_key}',
                    'Content-Type': 'application/json'
                },
                json={
                    'model': 'deepseek-chat',
                    'messages': [
                        {
                            'role': 'system',
                            'content': 'You are an expert in quantitative finance. Generate WorldQuant Brain alpha expressions in FASTEXPR format.'
                        },
                        {
                            'role': 'user',
                            'content': prompt
                        }
                    ],
                    'temperature': 0.7,
                    'max_tokens': 500
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                template = result['choices'][0]['message']['content'].strip()
                # Extract code if wrapped in markdown
                if '```' in template:
                    lines = template.split('\n')
                    template = '\n'.join([l for l in lines if not l.strip().startswith('```')])
                return template
            else:
                logger.error(f"DeepSeek API error: {response.status_code}")
                return self._generate_fallback_template(prompt)
                
        except Exception as e:
            logger.error(f"Error calling DeepSeek API: {e}")
            return self._generate_fallback_template(prompt)
    
    def _generate_with_deepseek(
        self, 
        prompt: str, 
        region: str,
        dataset_categories: List[str]
    ) -> Optional[str]:
        """Generate using DeepSeek API"""
        try:
            system_prompt = 'You are an expert in quantitative finance. Generate WorldQuant Brain alpha expressions in FASTEXPR format.'
            user_prompt = f"Region: {region}\n{prompt}"
            
            if dataset_categories:
                user_prompt += f"\nRequired categories: {', '.join(dataset_categories)}"
            
            response = requests.post(
                'https://api.deepseek.com/v1/chat/completions',
                headers={
                    'Authorization': f'Bearer {self.deepseek_api_key}',
                    'Content-Type': 'application/json'
                },
                json={
                    'model': 'deepseek-chat',
                    'messages': [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}
                    ],
                    'temperature': 0.7,
                    'max_tokens': 500
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                template = result['choices'][0]['message']['content'].strip()
                if '```' in template:
                    lines = template.split('\n')
                    template = '\n'.join([l for l in lines if not l.strip().startswith('```')])
                logger.debug("Generated template using DeepSeek")
                return template
        except Exception as e:
            logger.error(f"DeepSeek API error: {e}")
        
        return None
    
    def _generate_fallback_template(self, prompt: str, region: str = "USA") -> str:
        """Fallback template generation"""
        # Simple fallback - would use more sophisticated logic in production
        if 'momentum' in prompt.lower():
            return "ts_rank(close, 20)"
        elif 'mean reversion' in prompt.lower():
            return "-ts_rank(close - ts_mean(close, 20), 10)"
        elif 'volume' in prompt.lower():
            return "ts_rank(volume, 20)"
        else:
            return "ts_rank(close, 20)"

    def _finalize_simulation_ready_expression(
        self,
        template: Optional[str],
        available_operators: Optional[List[Dict]] = None,
        available_fields: Optional[List[Dict]] = None,
    ) -> Optional[str]:
        """Reject Phase C operator leaks before compile, refeed, storage, or simulation."""
        if not template:
            return None

        operators = available_operators or self._available_operator_pool()
        if not operators:
            return template

        allowed, reason, rejected = final_expression_operator_gate(
            template,
            operators,
            controlled_source="generic",
        )
        if allowed:
            return template

        logger.warning(
            "Rejected simulation-ready expression before validator/refeed: reason=%s operators=%s expression=%s",
            reason,
            rejected,
            template,
        )

        fields = available_fields or []
        if not fields:
            return None

        fallback = AlgorithmicTemplateGenerator(operators, fields)
        controlled_ts = fallback.phase_c_ts_builder.build()
        if controlled_ts:
            allowed, _, _ = final_expression_operator_gate(
                controlled_ts,
                operators,
                controlled_source="controlled_ts",
            )
            if allowed:
                logger.info("Using controlled Phase C fallback after final operator gate rejection")
                return controlled_ts

        safe_expression = fallback.safe_expression_builder.build()
        if safe_expression:
            allowed, _, _ = final_expression_operator_gate(
                safe_expression,
                operators,
                controlled_source="generic",
            )
            if allowed:
                logger.info("Using SafeExpressionBuilder fallback after final operator gate rejection")
                return safe_expression

        return None

    def _available_operator_pool(self) -> List[Dict]:
        if self.operator_fetcher and hasattr(self.operator_fetcher, "operators"):
            return self.operator_fetcher.operators or []
        if self.template_validator and getattr(self.template_validator, "operators", None):
            return self.template_validator.operators or []
        return []
    
    def generate_templates_batch(
        self, 
        prompts: List[str], 
        max_templates: int = 10
    ) -> List[str]:
        """
        Generate multiple templates from prompts
        
        Args:
            prompts: List of prompt strings
            max_templates: Maximum number of templates to generate
            
        Returns:
            List of alpha expressions
        """
        templates = []
        for prompt in prompts[:max_templates]:
            template = self.generate_template_from_prompt(prompt)
            if template:
                templates.append(template)
            time.sleep(0.5)  # Rate limiting
        
        logger.info(f"Generated {len(templates)} templates from {len(prompts)} prompts")
        return templates
    
    def generate_from_hypothesis(
        self, 
        hypothesis: str, 
        data_fields: List[str],
        region: str = "USA"
    ) -> List[str]:
        """
        Generate alpha expressions from a research hypothesis
        
        Args:
            hypothesis: Research hypothesis
            data_fields: Available data fields
            region: Region code
            
        Returns:
            List of alpha expressions
        """
        prompt = f"""
        Hypothesis: {hypothesis}
        Available data fields: {', '.join(data_fields[:10])}
        
        Generate 3 alpha expressions in FASTEXPR format that test this hypothesis.
        """
        
        templates = []
        for i in range(3):
            template = self.generate_template_from_prompt(prompt, region=region)
            if template:
                templates.append(template)
        
        return templates
    
    def get_data_fields_for_region(
        self,
        region: str,
        delay: int = 1,
        universe: str = None
    ) -> List[Dict]:
        """
        Get data fields for a specific region and delay with local caching
        (Matching generation_one approach)
        
        Args:
            region: Region code (USA, EUR, CHN, ASI, etc.)
            delay: Delay value (default: 1)
            universe: Universe code (e.g., "TOP3000", "MINVOL1M")
            
        Returns:
            List of data field dictionaries
        """
        if not self.data_field_fetcher:
            logger.warning("Data field fetcher not initialized")
            return []
        
        # Get universe from region configs if not provided
        if not universe:
            try:
                from .region_config import get_default_universe
                universe = get_default_universe(region)
            except ImportError:
                # Fallback if region_config not available
                universe_map = {
                    'USA': 'TOP3000',
                    'EUR': 'TOP2500',  # Fixed: was TOP3000
                    'CHN': 'TOP2000U',  # Fixed: was TOP3000
                    'ASI': 'MINVOL1M',
                    'GLB': 'TOP3000',
                    'IND': 'TOP500'
                }
                universe = universe_map.get(region, 'TOP3000')
        
        # Fetch data fields (will use cache if available)
        fields = self.data_field_fetcher.fetch_data_fields(
            region=region,
            delay=delay,
            universe=universe
        )
        
        # Store field types (including event input detection) in database
        if fields:
            self._store_field_types(fields, region, delay)
        
        # Update search engine with fetched fields
        if self.search_engine and fields:
            if region not in self.search_engine.data_fields:
                self.search_engine.data_fields[region] = []
            self.search_engine.data_fields[region] = fields
            # Rebuild index for this region
            self.search_engine._build_field_index_for_region(region, fields)
        
        return fields
    
    # ------------------------------------------------------------------
    # Field-safety helpers
    # ------------------------------------------------------------------
    _UNSAFE_FIELD_KEYWORDS = {
        # Event / timestamp fields
        "event",
        "announcement",
        "timestamp",
        "record_end_time",
        "record_start_time",
        "news31_amertimestamp",
        "news31_apactimestamp",
        "news_timestamp",
        "arrival_time",

        # Text / categorical / identifier fields
        "_iso",
        "iso",
        "crncy",
        "currency",
        "ticker",
        "symbol",
        "cusip",
        "isin",
        "sedol",
        "figi",
        "exchange",
        "country",
        "region_code",
        "language",
        "title",
        "headline",
        "body",
        "text",
        "word",
        "words",
        "sentence",
        "description",
        "audience",
        "category_code",
        "period",
        "fiscal_qtr",
        "fiscal_quarter",
        "cur_fiscal",
        "qtr",
        "quarter",
        "crncy",
        "currency",
        "_iso",
        "iso",        
        "expected_report",
        "expected_report_period",
        "report_period",
        "report",
        "besion_fonds_de_roulement",
        "fonds_de_roulement",
    }

    _UNSAFE_FIELD_TYPES = {
        "event",
        "events",
        "vector",
        "vectors",
    }

    _ECONOMIC_FIELD_KEYWORDS = {
        "roe",
        "roa",
        "roic",
        "margin",
        "cashflow",
        "cfo",
        "sales",
        "revenue",
        "eps",
        "estimate",
        "revision",
        "target",
        "growth",
        "debt",
        "leverage",
        "volatility",
        "beta",
        "turnover",
        "quality",
        "risk",
    }

    _MIN_ECONOMIC_FIELD_POOL_SIZE = 10

    def _field_id(self, field: Dict) -> str:
        """Return the canonical field id from a field dictionary."""
        if not isinstance(field, dict):
            return str(field or "")
        return str(
            field.get("id")
            or field.get("field_id")
            or field.get("name")
            or ""
        )

    def _field_text(self, field: Dict) -> str:
        """Flatten field metadata for conservative keyword/type checks."""
        if not isinstance(field, dict):
            return str(field or "").lower()

        parts = []
        keys = [
            "id",
            "field_id",
            "name",
            "description",
            "dataset",
            "datasetName",
            "category",
            "subcategory",
            "type",
            "fieldType",
            "dataType",
            "inputType",
            "outputType",
            "is_event_input",
            "isEventInput",
        ]

        for key in keys:
            value = field.get(key, "")
            if isinstance(value, dict):
                parts.extend(str(v) for v in value.values())
            else:
                parts.append(str(value))

        return " ".join(parts).lower()

    def _metadata_marks_event_input(self, field: Dict) -> bool:
        """Detect event/vector fields from API metadata."""
        if not isinstance(field, dict):
            return False

        truthy = {"1", "true", "yes", "y"}
        for flag_key in ("is_event_input", "isEventInput", "eventInput", "isEvent"):
            if str(field.get(flag_key, "")).strip().lower() in truthy:
                return True

        type_values = []
        for type_key in ("type", "fieldType", "dataType", "inputType", "outputType"):
            value = field.get(type_key, "")
            if isinstance(value, dict):
                type_values.extend(str(v).lower() for v in value.values())
            else:
                type_values.append(str(value).lower())

        if any(t in self._UNSAFE_FIELD_TYPES for t in type_values):
            return True

        text = self._field_text(field)
        return any(keyword in text for keyword in self._UNSAFE_FIELD_KEYWORDS)

    def _load_db_event_input_fields(self, region: str = None, delay: int = None) -> set:
        """Load field ids that have been stored or learned as event inputs."""
        import sqlite3

        try:
            from ..storage.backtest_storage import BacktestStorage
            storage = BacktestStorage(self.db_path)

            conn = sqlite3.connect(storage.db_path)
            cursor = conn.cursor()

            tables = {
                row[0]
                for row in cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "field_types" not in tables:
                conn.close()
                return set()

            cols = [row[1] for row in cursor.execute("PRAGMA table_info(field_types)").fetchall()]
            field_col = "field_id" if "field_id" in cols else ("id" if "id" in cols else None)
            if not field_col:
                conn.close()
                return set()

            where_parts = []
            if "is_event_input" in cols:
                where_parts.append("COALESCE(is_event_input, 0) = 1")
            if "field_type" in cols:
                where_parts.append("LOWER(COALESCE(field_type, '')) IN ('event', 'events', 'vector', 'vectors')")
            if "category" in cols:
                where_parts.append("LOWER(COALESCE(category, '')) LIKE '%event%'")
            if "field_data" in cols:
                where_parts.append("LOWER(COALESCE(field_data, '')) LIKE '%\"event%'")
                where_parts.append("LOWER(COALESCE(field_data, '')) LIKE '%\"vector%'")

            if not where_parts:
                conn.close()
                return set()

            sql = f"SELECT DISTINCT {field_col} FROM field_types WHERE " + " OR ".join(where_parts)
            result = {
                str(row[0]).lower()
                for row in cursor.execute(sql).fetchall()
                if row and row[0]
            }

            conn.close()
            return result

        except Exception as e:
            logger.debug(f"Failed to load DB event-input fields: {e}")
            return set()

    def _is_safe_data_field(self, field: Dict, db_event_input_fields: set = None) -> bool:
        """Return False for fields that should not be used in generic templates."""
        field_id = self._field_id(field).lower()
        db_event_input_fields = db_event_input_fields or set()

        if field_id and field_id in db_event_input_fields:
            logger.debug(f"Field blocked by DB event-input list: {field_id}")
            return False

        if self._metadata_marks_event_input(field):
            return False

        return True

    def _is_economic_numeric_field(self, field: Dict) -> bool:
        """Return True for safe-field metadata with economic numeric signal names."""
        text = self._field_text(field)
        return any(keyword in text for keyword in self._ECONOMIC_FIELD_KEYWORDS)

    def _filter_safe_data_fields(self, fields: List[Dict], region: str = None, delay: int = None) -> List[Dict]:
        """Filter data fields before generation/placeholder replacement."""
        if not fields:
            return []

        db_event_input_fields = self._load_db_event_input_fields(region=region, delay=delay)
        safe_fields = [
            field for field in fields
            if self._is_safe_data_field(field, db_event_input_fields=db_event_input_fields)
        ]

        economic_fields = [
            field for field in safe_fields
            if self._is_economic_numeric_field(field)
        ]

        filtered_fields = (
            economic_fields
            if len(economic_fields) >= self._MIN_ECONOMIC_FIELD_POOL_SIZE
            else safe_fields
        )

        logger.debug(
            f"Safe data field filter for {region or 'N/A'} delay={delay}: "
            f"{len(fields)} -> {len(filtered_fields)} "
            f"(safe={len(safe_fields)}, economic={len(economic_fields)}, "
            f"db_event_inputs={len(db_event_input_fields)})"
        )

        return filtered_fields

    def _store_field_types(self, fields: List[Dict], region: str, delay: int):
        """Store field type information including conservative event-input detection."""
        try:
            import sqlite3
            import json
            from ..storage.backtest_storage import BacktestStorage

            storage = BacktestStorage(self.db_path)
            conn = sqlite3.connect(storage.db_path)
            cursor = conn.cursor()

            for field in fields:
                field_id = self._field_id(field)
                if not field_id:
                    continue

                field_type = (
                    field.get("type")
                    or field.get("fieldType")
                    or field.get("dataType")
                    or "REGULAR"
                )
                category = field.get("category", {})
                category_name = category.get("name", "") if isinstance(category, dict) else str(category)

                is_event_input = self._metadata_marks_event_input(field)

                cursor.execute(
                    """
                    INSERT OR REPLACE INTO field_types
                    (field_id, region, delay, field_type, is_event_input, category, field_data, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    (
                        field_id,
                        region,
                        delay,
                        str(field_type),
                        1 if is_event_input else 0,
                        category_name,
                        json.dumps(field),
                    ),
                )

            conn.commit()
            conn.close()

            logger.debug(f"Stored {len(fields)} field types for {region} delay={delay}")
        except Exception as e:
            logger.debug(f"Failed to store field types: {e}")

    def generate_templates_for_region(
        self,
        region: str,
        num_templates: int = 10
    ) -> List[Dict]:
        """
        Generate templates for a specific region with self-correcting AST validation
        
        Args:
            region: Region code
            num_templates: Number of templates to generate
            
        Returns:
            List of template dictionaries with 'template' key
        """
        templates = []
        
        # Get data fields for region
        data_fields = self.get_data_fields_for_region(region)
        raw_field_count = len(data_fields) if data_fields else 0
        data_fields = self._filter_safe_data_fields(data_fields, region=region, delay=1)

        if not data_fields:
            logger.warning(
                f"No safe non-event data fields available for {region} "
                f"after filtering {raw_field_count} raw fields"
            )
            return templates
        
        # Update validator with operators and fields
        if self.template_validator:
            validator = self.template_validator
            # Update operators if not already set
            if self.operator_fetcher:
                operators = self.operator_fetcher.operators
                if operators:
                    # Update parser if AST is enabled, otherwise update stored operators list
                    if validator.use_ast and validator.parser:
                        if not validator.parser.operators:
                            validator.parser.add_operators(operators)
                            logger.info(f"?Updated validator with {len(operators)} operators")
                    else:
                        validator.operators = operators
                        logger.info(f"?Updated validator with {len(operators)} operators (AST disabled)")
            
            # Update data fields for this region
            if validator.use_ast and validator.parser:
                validator.parser.add_data_fields(data_fields)
                logger.info(f"?Updated validator with {len(data_fields)} data fields for {region}")
            else:
                validator.data_fields = data_fields
                logger.info(f"?Updated validator with {len(data_fields)} data fields for {region} (AST disabled)")
        
        # Get storage instance for template similarity checking
        from ..storage.backtest_storage import BacktestStorage
        storage = BacktestStorage(self.db_path)
        
        # Don't load all templates upfront - use targeted queries instead (resource efficient)
        logger.info(f"📊 Template generation for {region} (using targeted database queries)")
        
        # Generate templates using Ollama with v2-style step-by-step approach
        max_retries_per_template = 5  # Maximum retries if template is too similar
        for i in range(num_templates):
            retry_count = 0
            template = None
            
            while retry_count < max_retries_per_template:
                try:
                    logger.info(f"🔄 Generating template {i+1}/{num_templates} for {region} (attempt {retry_count + 1})")
                    
                    # Use enhanced prompt engineering with operator+field combinations
                    prompt = f"""Generate a WorldQuant Brain FASTEXPR alpha expression for {region} region.

The expression should combine OPERATORS (functions like ts_rank, ts_delta, rank) with DATA FIELDS (variables like {region}.MCAP, {region}.RETURN).

Generate a valid FASTEXPR expression that uses operator(data_field, parameters) syntax."""
                    
                    # Get available operators and fields for this region
                    available_operators = None
                    available_fields = data_fields  # Already fetched above
                    successful_patterns = None
                    
                    if self.operator_fetcher:
                        available_operators = self.operator_fetcher.operators if hasattr(self.operator_fetcher, 'operators') else None
                    
                    if self.template_validator and self.template_validator.corrector:
                        # Get AST-extracted patterns for better guidance
                        successful_patterns = self.template_validator.corrector.get_successful_patterns(limit=5)
                    
                    # Add similarity avoidance context (query only recent templates for performance)
                    avoidance_context = ""
                    # Only fetch last 10 templates for avoidance context (not all templates)
                    recent_templates = storage.get_all_templates(region=region, limit=10)
                    if recent_templates:
                        from ..core.template_similarity import TemplateSimilarityChecker
                        similarity_checker = TemplateSimilarityChecker()
                        
                        # Extract operators and fields from recent templates for context
                        all_ops = set()
                        all_fields = set()
                        for existing in recent_templates:
                            all_ops.update(similarity_checker.extract_operators(existing))
                            all_fields.update(similarity_checker.extract_fields(existing))
                        
                        avoidance_context = f"\n\nAVOID SIMILARITY: Do NOT generate templates similar to these recent ones:\n"
                        avoidance_context += "\n".join([f"  - {t[:60]}..." for t in recent_templates[:5]])
                        avoidance_context += f"\n\nCommon operators already used: {', '.join(list(all_ops)[:10])}"
                        avoidance_context += f"\nCommon fields already used: {', '.join(list(all_fields)[:5])}"
                        avoidance_context += "\n\nGenerate a COMPLETELY DIFFERENT expression with different operators and fields!"
                    
                    # V2 Approach: Use placeholder-based generation to avoid misspelling
                    # Step 1: Randomly/weighted pick data fields by index
                    import random
                    selected_field_indices = self._select_fields_v2(data_fields, num_fields=random.randint(2, 4))
                    selected_fields = [data_fields[i] for i in selected_field_indices if i < len(data_fields)]
                    
                    # Step 2: Randomly/weighted pick operators
                    if available_operators:
                        selected_operator_indices = self._select_operators_v2(available_operators, num_operators=random.randint(2, 4))
                        selected_operators = [available_operators[i] for i in selected_operator_indices if i < len(available_operators)]
                    else:
                        selected_operators = available_operators
                    
                    # Step 3: Generate template with placeholders
                    template = self.generate_template_from_prompt(prompt, region=region, use_ollama=True)
                    
                    # If generation failed, try direct Ollama call with placeholder approach
                    if not template and self.ollama_manager.is_available:
                        template = self.ollama_manager.generate_template(
                            prompt,
                            region=region,
                            avoid_duplicates_context=avoidance_context,
                            available_operators=selected_operators,
                            available_fields=selected_fields,  # Pass selected fields for placeholder mapping
                            successful_patterns=successful_patterns,
                            use_placeholder_fields=True  # Enable V2 placeholder approach
                        )
                    
                    # Step 4: Replace placeholders with actual operator names and field IDs
                    if template and selected_operators:
                        template = self._replace_operator_placeholders(template, selected_operators)
                    if template and selected_fields:
                        template = self._replace_field_placeholders(template, selected_fields, region=region)

                    template = self._finalize_simulation_ready_expression(
                        template,
                        available_operators,
                        data_fields,
                    )
                    
                    if not template:
                        logger.warning(f"Failed to generate template {i+1}, attempt {retry_count + 1}")
                        get_runtime_generation_stats().record_rejection("template_generation_failed")
                        retry_count += 1
                        continue
                    
                    # Check similarity with existing templates (query only when needed)
                    similar_templates = storage.check_template_similarity(
                        template, 
                        region=region,
                        similarity_threshold=0.7,
                        max_check=100  # Only check last 100 templates for performance
                    )
                    
                    if similar_templates:
                        logger.warning(f"⚠️ Template {i+1} is too similar to existing templates (similarity: {similar_templates[0][1]:.2f})")
                        logger.warning(f"   Similar to: {similar_templates[0][0][:60]}...")
                        logger.info(f"   Retrying with different template...")
                        get_runtime_generation_stats().record_rejection("template_similarity")
                        retry_count += 1
                        template = None  # Reset to retry
                        continue
                    
                    # Template is unique enough, break retry loop
                    break
                    
                except Exception as e:
                    logger.error(f"Error generating template {i+1}, attempt {retry_count + 1}: {e}")
                    retry_count += 1
                    continue
            
            # If we still don't have a template after retries, skip
            if not template:
                logger.warning(f"⚠️ Failed to generate unique template {i+1} after {max_retries_per_template} attempts, skipping")
                get_runtime_generation_stats().record_rejection("unique_template_generation_failed")
                continue
            
            # Validate and fix using self-correcting AST and compiler
            try:
                if self.template_validator:
                    # Use compiler for full compilation pipeline
                    compile_result = self.template_validator.compile_template(template, optimize=False)
                    
                    if compile_result.success:
                        # Compilation successful - use optimized expression if available
                        if compile_result.final_expression and compile_result.final_expression != template:
                            logger.debug(f"Compiler generated expression: {compile_result.final_expression[:80]}...")
                            template = compile_result.final_expression
                            template = self._finalize_simulation_ready_expression(
                                template,
                                available_operators,
                                data_fields,
                            )
                            if not template:
                                get_runtime_generation_stats().record_rejection("template_final_gate_failed")
                                continue
                        
                        # Learn from successful compilation
                        self.template_validator.learn_from_success(template)
                        logger.info(f"?Template {i+1} compiled successfully (complexity: {compile_result.metadata.get('complexity', 'N/A')})")
                    else:
                        # Compilation failed - try traditional validation and fixing
                        logger.warning(f"⚠️ Template {i+1} compilation failed: {compile_result.errors[0].message if compile_result.errors else 'Unknown error'}")
                        get_runtime_generation_stats().record_rejection("compile_failed")
                        is_valid, error_msg, suggested_fix = self.template_validator.validate_template(template, region)
                        
                        if not is_valid:
                            # Try to fix using both AST and prompt engineering
                            fixed_template, fixes = self.template_validator.fix_template(template, error_msg, region)
                            if fixes:
                                logger.info(f"🔧 Fixed template {i+1} with {len(fixes)} corrections: {fixes}")
                                template = fixed_template
                                template = self._finalize_simulation_ready_expression(
                                    template,
                                    available_operators,
                                    data_fields,
                                )
                                if not template:
                                    get_runtime_generation_stats().record_rejection("template_final_gate_failed")
                                    continue
                                # Re-compile to verify
                                compile_result = self.template_validator.compile_template(template, optimize=False)
                                if compile_result.success:
                                    logger.info(f"?Template {i+1} fixed and compiled")
                                    template = self._finalize_simulation_ready_expression(
                                        template,
                                        available_operators,
                                        data_fields,
                                    )
                                    if not template:
                                        get_runtime_generation_stats().record_rejection("template_final_gate_failed")
                                        continue
                                    self.template_validator.learn_from_success(template)
                                else:
                                    logger.warning(f"⚠️ Template {i+1} still invalid after fixes, but including it")
                            else:
                                logger.warning(f"⚠️ Could not fix template {i+1}, skipping")
                                get_runtime_generation_stats().record_rejection("template_fix_failed")
                                continue
                        else:
                            # Traditional validation passed
                            self.template_validator.learn_from_success(template)
                
                # Extract operators and fields for storage
                from ..core.template_similarity import TemplateSimilarityChecker
                similarity_checker = TemplateSimilarityChecker()
                operators_used = list(similarity_checker.extract_operators(template))
                fields_used = list(similarity_checker.extract_fields(template))
                get_runtime_generation_stats().record_operator_usage(template)
                
                # Store template in database
                storage.store_template(
                    template=template,
                    region=region,
                    operators_used=operators_used,
                    fields_used=fields_used
                )
                
                # No need to keep in memory - we'll query when needed (resource efficient)
                
                # Add to results
                templates.append({
                    'template': template,
                    'region': region,
                    'index': i + 1
                })
                logger.info(f"?Generated unique template {i+1}: {template[:80]}...")
                
            except Exception as e:
                logger.error(f"Error processing template {i+1}: {e}", exc_info=True)
                continue
        
        logger.info(f"?Generated {len(templates)}/{num_templates} templates for {region}")
        return templates
    
    def _select_fields_v2(self, data_fields: List[Dict], num_fields: int = 3) -> List[int]:
        """V2 Approach: Select safer field indices.

        The returned indices still refer to the original data_fields list, so
        downstream mapping behavior is unchanged.  The only change is that
        event/vector/timestamp fields are not offered to generic FASTEXPR
        templates.
        """
        import random

        if not data_fields or num_fields <= 0:
            return []

        db_event_input_fields = self._load_db_event_input_fields()
        safe_indices = []
        economic_indices = []

        for idx, field in enumerate(data_fields):
            if not self._is_safe_data_field(field, db_event_input_fields=db_event_input_fields):
                continue

            safe_indices.append(idx)
            if self._is_economic_numeric_field(field):
                economic_indices.append(idx)

        candidate_indices = economic_indices if len(economic_indices) >= num_fields else safe_indices

        if not candidate_indices:
            logger.warning(
                "Safe field filter removed all fields; returning no field indices "
                "instead of falling back to event/vector fields."
            )
            return []

        num_fields = min(num_fields, len(candidate_indices))
        selected_indices = random.sample(candidate_indices, num_fields)

        logger.debug(
            f"Selected safe field indices: {selected_indices} "
            f"(safe={len(safe_indices)}, economic={len(economic_indices)}, "
            f"total={len(data_fields)}, db_event_inputs={len(db_event_input_fields)})"
        )

        return selected_indices

    def _operator_name(self, op: Dict) -> str:
        """Return canonical operator name."""
        if not isinstance(op, dict):
            return str(op or "")
        return str(op.get("name") or op.get("id") or "").strip()

    def _operator_input_count(self, op: Dict) -> int:
        """Best-effort extraction of operator input count from metadata."""
        import re

        if not isinstance(op, dict):
            return 0

        for key in ("input_count", "inputCount", "num_inputs", "numInputs", "arity"):
            value = op.get(key)
            if value is not None:
                try:
                    return int(value)
                except Exception:
                    pass

        text_parts = []
        for key in ("definition", "description", "documentation", "usage"):
            value = op.get(key, "")
            if isinstance(value, dict):
                text_parts.extend(str(v) for v in value.values())
            else:
                text_parts.append(str(value))

        text = " ".join(text_parts).lower()

        match = re.search(r"takes\s+(\d+)\s+input", text)
        if match:
            return int(match.group(1))

        match = re.search(r"(\d+)\s+input", text)
        if match:
            return int(match.group(1))

        return 0
    
    def _select_operators_v2(self, operators: List[Dict], num_operators: int = 3) -> List[int]:
        """Select safer operators for placeholder templates.

        Generic templates often look like OPERATOR1(DATA_FIELD1).
        Therefore we should avoid selecting binary arithmetic operators such as add,
        subtract, multiply and divide as generic OPERATOR placeholders.
        """
        import random

        if not operators or num_operators <= 0:
            return []

        preferred_unary_ops = {
            "rank",
            "normalize",
            "winsorize",
            "zscore",
            "log",
            "sqrt",
            "abs",
            "reverse",
            "densify",
            "to_nan",
            "ts_rank",
            "ts_zscore",
        }

        filtered_operators, blocked_counts = filter_operator_pool(
            operators,
            min_size=1,
            context="template_generator_operator_selection",
        )
        get_runtime_generation_stats().add_phase_blocked_counts(blocked_counts)
        if not filtered_operators:
            logger.warning(
                "Phase policy removed all generic operators; returning no operator indices."
            )
            return []

        original_index_by_identity = {id(op): idx for idx, op in enumerate(operators)}
        safe_indices = []
        preferred_indices = []

        for op in filtered_operators:
            idx = original_index_by_identity.get(id(op))
            if idx is None:
                continue
            name = self._operator_name(op).lower()

            if not name:
                continue

            input_count = self._operator_input_count(op)

            # If metadata clearly says this operator needs >1 inputs, do not use it
            # for generic OPERATOR placeholders.
            if input_count and input_count > 1:
                continue

            safe_indices.append(idx)

            if name in preferred_unary_ops:
                preferred_indices.append(idx)

        candidate_indices = preferred_indices if len(preferred_indices) >= num_operators else safe_indices

        if not candidate_indices:
            logger.warning(
                "Safe operator filter removed all Phase-compatible operators; returning no operator indices."
            )
            return []

        num_operators = min(num_operators, len(candidate_indices))
        selected_indices = random.sample(candidate_indices, num_operators)

        logger.debug(
            f"Selected safe operator indices: {selected_indices} "
            f"(safe={len(safe_indices)}, preferred={len(preferred_indices)}, total={len(operators)})"
        )

        return selected_indices
    
    def _replace_field_placeholders(self, template: str, selected_fields: List[Dict], region: str = None) -> str:
        """Replace DATA_FIELD1, DATA_FIELD2, etc. with actual safe field IDs.

        This is the final gate before a template becomes a real expression.  It
        therefore checks both API metadata and DB-learned event-input fields.
        """
        import re

        if not template or not selected_fields:
            return template

        db_event_input_fields = self._load_db_event_input_fields(region=region, delay=1)
        safe_selected_fields = []

        for field in selected_fields:
            field_id = self._field_id(field)
            if self._is_safe_data_field(field, db_event_input_fields=db_event_input_fields):
                safe_selected_fields.append(field)
            else:
                get_runtime_generation_stats().record_rejection("unsafe_event_field_selected")
                logger.warning(
                    f"Skipping unsafe/event field during placeholder replacement: {field_id}"
                )

        # If all selected fields are unsafe, fetch a fresh safe pool for the region.
        if not safe_selected_fields and region:
            try:
                all_fields = self.get_data_fields_for_region(region)
                safe_selected_fields = self._filter_safe_data_fields(all_fields, region=region, delay=1)
                logger.warning(
                    f"Recovered {len(safe_selected_fields)} safe fields from full region field pool for {region}"
                )
            except Exception as e:
                logger.warning(f"Could not recover safe fields for region {region}: {e}")

        if not safe_selected_fields:
            logger.warning(
                "No safe fields available during placeholder replacement; rejecting template."
            )
            get_runtime_generation_stats().record_rejection("unsafe_event_field_selected")
            return None

        field_mapping = {}

        for i, field in enumerate(safe_selected_fields[:10], start=1):
            field_id = self._field_id(field)
            if field_id:
                field_mapping[f"DATA_FIELD{i}"] = field_id
                field_mapping[f"data_field{i}"] = field_id
                field_mapping[f"Data_Field{i}"] = field_id

        result = template
        replacements_made = []

        for placeholder, actual_field in field_mapping.items():
            pattern = r"\b" + re.escape(placeholder) + r"\b"
            if re.search(pattern, result, flags=re.IGNORECASE):
                result = re.sub(pattern, actual_field, result, flags=re.IGNORECASE)
                replacements_made.append(f"{placeholder} -> {actual_field}")
                logger.debug(f"Replaced {placeholder} -> {actual_field}")

        if replacements_made:
            logger.info(
                f"?Safe field placeholder replacement ({len(replacements_made)} replacements): "
                f"{template[:50]}... -> {result[:50]}..."
            )

        return result

    def _replace_operator_placeholders(self, template: str, selected_operators: List[Dict]) -> str:
        """V3 Approach: Replace OPERATOR1, OPERATOR2, etc. with actual operator names"""
        import re
        
        if not template or not selected_operators:
            return template
        
        # Create operator mapping: OPERATOR1 -> first operator, OPERATOR2 -> second operator, etc.
        # Support both uppercase (OPERATOR1) and lowercase (operator1) variants
        operator_mapping = {}
        for i, op in enumerate(selected_operators[:10], start=1):  # Support up to OPERATOR10
            operator_name = op.get('name', '')
            if operator_name:
                # Map both uppercase and lowercase variants
                operator_mapping[f'OPERATOR{i}'] = operator_name
                operator_mapping[f'operator{i}'] = operator_name
                operator_mapping[f'Operator{i}'] = operator_name
        
        # Replace placeholders with actual operator names (word boundary to avoid partial matches)
        result = template
        replacements_made = []
        for placeholder, actual_operator in operator_mapping.items():
            # Use word boundary to ensure exact match, case-insensitive
            pattern = r'\b' + re.escape(placeholder) + r'\b'
            if re.search(pattern, result, flags=re.IGNORECASE):
                selected_operator = selected_operators[(int(re.search(r'\d+', placeholder).group()) - 1)]
                is_valid, reason = self._validate_operator_placeholder_shape(
                    result,
                    placeholder,
                    selected_operator,
                )
                if not is_valid:
                    logger.warning(
                        "Rejecting operator placeholder replacement: placeholder=%s operator=%s reason=%s",
                        placeholder,
                        actual_operator,
                        reason,
                    )
                    get_runtime_generation_stats().record_rejection(reason)
                    return None
                result = re.sub(pattern, actual_operator, result, flags=re.IGNORECASE)
                replacements_made.append(f"{placeholder} -> {actual_operator}")
                logger.debug(f"Replaced {placeholder} -> {actual_operator}")
        
        if result != template:
            logger.info(f"?Operator placeholder replacement ({len(replacements_made)} replacements): {template[:50]}... -> {result[:50]}...")

        if re.search(r"\bOPERATOR\d+\b", result, flags=re.IGNORECASE):
            logger.warning("Rejecting template with unreplaced operator placeholders after fallback replacement.")
            get_runtime_generation_stats().record_rejection("missing_placeholder_selection")
            return None
        
        return result

    def _validate_operator_placeholder_shape(self, expression: str, placeholder: str, operator: Dict) -> tuple:
        args = self._extract_call_args(expression, placeholder)
        if args is None:
            return False, "operator_arity_mismatch"

        name = self._operator_name(operator).lower()
        if name in {"ts_add", "ts_subtract", "ts_multiply", "ts_divide", "ts_log", "ts_sqrt"}:
            return False, "guessed_ts_replacement_blocked"
        arity = self._strict_operator_arity(operator, name)
        arg_count = len(args)

        if arity == 1 and arg_count > 1:
            return False, "malformed_unary_extra_param"
        if arity and arg_count != arity:
            return False, "operator_arity_mismatch"
        return True, ""

    def _strict_operator_arity(self, operator: Dict, name: str = "") -> int:
        strict_arity = {
            "quantile": 1,
            "hump": 1,
            "log": 1,
            "sqrt": 1,
            "to_nan": 1,
            "equal": 2,
            "greater": 2,
            "in": 2,
            "add": 2,
            "subtract": 2,
            "multiply": 2,
            "divide": 2,
            "signed_power": 2,
        }
        if name in strict_arity:
            return strict_arity[name]
        return self._operator_input_count(operator)

    def _extract_call_args(self, expression: str, placeholder: str) -> Optional[List[str]]:
        match = re.search(r"\b" + re.escape(placeholder) + r"\s*\(", expression, re.IGNORECASE)
        if not match:
            return None

        start = match.end()
        depth = 1
        current = []
        args = []
        i = start
        while i < len(expression) and depth > 0:
            char = expression[i]
            if char == "(":
                depth += 1
                current.append(char)
            elif char == ")":
                depth -= 1
                if depth == 0:
                    arg = "".join(current).strip()
                    if arg:
                        args.append(arg)
                    break
                current.append(char)
            elif char == "," and depth == 1:
                args.append("".join(current).strip())
                current = []
            else:
                current.append(char)
            i += 1

        if depth != 0:
            return None
        return args

